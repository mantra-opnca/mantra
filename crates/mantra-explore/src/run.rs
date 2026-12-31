use crate::field::SurfaceField;
use crate::minimize::{minimize, MinimizeSettings};
use crate::report::*;
use crate::request::*;
use crate::sensitivity::{aggregate, failure_indicator, mean_variance, pick_freeze};
use mantra_data::SegmentedPopulation;
use mantra_engine::sobol::ScrambledSobol;
use mantra_information::{
    population_agq_nll_gradient_cached, population_laplace_nll_implicit_adjoint_gradient_cached,
};
use mantra_model::chart_coordinate::{
    find_coordinate, labels_of, ChartCoordinate, CoordinateTarget,
};
use mantra_model::{ApproximationKind, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError};
use sha2::{Digest, Sha256};

/// `(x, value, gradient_max_norm, iterations, evaluations, converged, at_bound)`.
type ProfileRun = (Vec<f64>, f64, f64, usize, usize, bool, bool);

#[derive(Debug, Clone)]
pub struct Exploration {
    pub report: ExplorationReport,
    /// What this run's point stream was produced under (its first line, see [`StreamHeader`]).
    pub header: StreamHeader,
    pub points: Vec<PointRecord>,
}

/// Everything the grid engine needs about a surface, independent of what produces it. The
/// population path builds one from a `PopulationMetricField`; analytical fixtures build one from
/// closures, so tests exercise the production grid/profile/summary code against exact answers.
type Scalar<'a> = dyn Fn(&[f64]) -> Result<f64, String> + Sync + 'a;
type Vector<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + Sync + 'a;

/// What the objective's Laplace evaluations said of their blocks' mode searches, kept for the
/// points that report their values (issue #283).
///
/// The objective records each evaluation here by its chart coordinates. Only an evaluation with
/// a block whose search stopped short is kept, so a run whose searches all converge keeps
/// nothing. A point's value is the objective at exactly its reported coordinates (the start, or
/// the minimizer's accepted iterate), so the blocks kept there are the ones behind that value.
pub struct BlockMemo {
    kind: mantra_information::BlockKind,
    /// Blocks per evaluation, from the last one recorded.
    blocks: std::sync::atomic::AtomicUsize,
    stopped: std::sync::Mutex<StoppedBlocks>,
}

/// The blocks that stopped short, by the bits of the coordinates they were evaluated at.
type StoppedBlocks = std::collections::HashMap<Vec<u64>, Vec<String>>;

impl BlockMemo {
    pub fn new(kind: mantra_information::BlockKind) -> Self {
        Self {
            kind,
            blocks: std::sync::atomic::AtomicUsize::new(0),
            stopped: std::sync::Mutex::new(StoppedBlocks::new()),
        }
    }

    fn key(coordinates: &[f64]) -> Vec<u64> {
        coordinates.iter().map(|value| value.to_bits()).collect()
    }

    /// One evaluation of the objective at `coordinates`.
    pub fn record(
        &self,
        coordinates: &[f64],
        evaluation: &mantra_information::ObjectiveEvaluation,
    ) {
        self.blocks.store(
            evaluation.blocks.len(),
            std::sync::atomic::Ordering::Relaxed,
        );
        let unconverged = evaluation.unconverged_blocks();
        if !unconverged.is_empty() {
            self.stopped
                .lock()
                .expect("block memo lock")
                .insert(Self::key(coordinates), unconverged);
        }
    }

    /// The blocks whose search stopped short in the evaluation at `coordinates`.
    pub fn unconverged_at(&self, coordinates: &[f64]) -> Vec<String> {
        self.stopped
            .lock()
            .expect("block memo lock")
            .get(&Self::key(coordinates))
            .cloned()
            .unwrap_or_default()
    }
}

/// A map from one chart's coordinates to another's.
pub type ChartMap<'a> = dyn Fn(&[f64]) -> Vec<f64> + Sync + 'a;

/// A context's view of a [`BlockMemo`]: the memo is keyed in the model's chart, and `to_model`
/// maps a point of the context's own chart there (a directional profile's rotated frame).
#[derive(Clone, Copy)]
pub struct SurfaceBlocks<'a> {
    pub memo: &'a BlockMemo,
    pub to_model: Option<&'a ChartMap<'a>>,
}

impl SurfaceBlocks<'_> {
    fn unconverged_at(&self, coordinates: &[f64]) -> Vec<String> {
        match self.to_model {
            Some(to_model) => self.memo.unconverged_at(&to_model(coordinates)),
            None => self.memo.unconverged_at(coordinates),
        }
    }
}

pub struct SurfaceContext<'a> {
    pub anchor_kind: String,
    /// The chart's coordinates by what each moves, in `anchor`'s order.
    pub coordinates: Vec<ChartCoordinate>,
    /// The model behind the surface, which says why a declared parameter has no coordinate;
    /// `None` for a surface with none.
    pub plan: Option<&'a ExecutableModelPlan>,
    pub natural_parameter_names: Vec<String>,
    pub anchor: Vec<f64>,
    pub evaluand_description: String,
    /// The objective the chart `gradient` differentiates, named in the `gradient_activity`
    /// summary. `None` is the plain-structure `LaplaceContinuous` implicit-adjoint gradient.
    pub gradient_objective: Option<String>,
    /// The objective the points score, where it is not the request's `marginal_approximation`:
    /// `FixedEffectsLikelihood` for a plan with no random effect (issues #389, #410), or a
    /// supplied objective's own name (#329). `None` scores the declared approximation.
    pub objective_name: Option<String>,
    pub random_effect_treatment: String,
    pub objective: &'a Scalar<'a>,
    /// What `objective`'s Laplace evaluations said of their blocks; `None` for a surface with no
    /// Laplace evaluation behind its values.
    pub blocks: Option<SurfaceBlocks<'a>>,
    pub natural: &'a Vector<'a>,
    /// Chart gradient of `objective` over *all* coordinates; needed only by `gradient_activity`.
    pub gradient: Option<&'a Vector<'a>>,
    /// Full-dimension Riemannian metric at a chart point; needed only by `fisher_radial`.
    pub metric: Option<&'a crate::radial::MetricFn<'a>>,
    /// What `metric` is, for the report.
    pub metric_description: String,
}

pub fn run_exploration(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &ExplorationRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<Exploration, String> {
    run_exploration_with(
        plan,
        population,
        request,
        policy,
        lineage,
        &ExploreOptions::default(),
    )
}

pub fn run_exploration_with(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &ExplorationRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
    options: &ExploreOptions,
) -> Result<Exploration, String> {
    request.validate()?;
    let model_hash = lineage.model_sha256.clone();
    with_surface_context(plan, population, request, policy, &model_hash, |context| {
        explore_surface_with(request, context, lineage, options)
    })
}

/// Builds the [`SurfaceContext`] a validated `request` names (its evaluand, marginal approximation
/// and radial metric choose the field) and hands it to `run`. The context borrows closures over the
/// field, so it cannot be returned; a caller that needs the same surface under another driver (the
/// directional profile of issue #47) supplies it here rather than rebuilding the field.
pub(crate) fn with_surface_context<R>(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &ExplorationRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
    run: impl FnOnce(&SurfaceContext<'_>) -> Result<R, String>,
) -> Result<R, String> {
    let evaluand = &request.evaluands[0];
    if let Some(supplied) = &evaluand.supplied {
        return Err(format!(
            "the supplied {} {} is scored by its caller's own surface \
             (`explore_surface`); `mantra explore` builds no surface for it",
            match evaluand.kind {
                EvaluandKind::SuppliedQuantity => "quantity",
                _ => "objective",
            },
            supplied.name
        ));
    }
    // The metric the field is built with: the evaluand's own for a metric functional, the design's
    // for the radial audit, the optimizer's otherwise (never read for a value then).
    let metric_kind = match (evaluand.kind, evaluand.metric, &request.design) {
        (EvaluandKind::MetricLogDeterminant | EvaluandKind::MetricMinEigenvalue, Some(m), _) => m,
        (
            _,
            _,
            DesignSpec::FisherRadial {
                metric:
                    metric @ (RadialMetric::ObservedLaplaceHessian
                    | RadialMetric::ObservedAdaptiveGaussHermiteHessian),
                ..
            },
        ) => *metric,
        // A FREM plan has no expected blocks (issue #212), so a field that reads no metric is built
        // with the one it has; a radial design still says which it wants (issue #512).
        (_, _, design)
            if plan.frem().is_some() && !matches!(design, DesignSpec::FisherRadial { .. }) =>
        {
            RadialMetric::ObservedLaplaceHessian
        }
        _ => RadialMetric::ExpectedBlockProduct,
    };
    let approximation = request.marginal_approximation.resolve();
    let agq_nodes = match approximation.kind() {
        ApproximationKind::Laplace => None,
        ApproximationKind::AdaptiveGaussHermite(spec) => Some(spec),
        ApproximationKind::ExpectedCurvature => {
            return Err(crate::request::EXPECTED_CURVATURE_REFUSAL.into());
        }
    };
    // A plan with no random effect has one objective, the likelihood of its records, whichever
    // approximation the request names (issue #389): it is never called Laplace or AGQ (#410).
    let fixed_effects = plan.eta_dimension() == 0;
    let objective_name = mantra_model::population_objective_name(
        plan.eta_dimension(),
        &approximation.kind().declared_objective_name(),
    );
    let laplace_name = mantra_model::population_objective_name(
        plan.eta_dimension(),
        mantra_model::LAPLACE_CONTINUOUS_NAME,
    );
    let field = SurfaceField::new(plan, population, policy, approximation, metric_kind)
        .map_err(|e| e.to_string())?;
    let structured = !field.is_plain();
    let metric_description = match (metric_kind, structured) {
        (RadialMetric::ObservedLaplaceHessian, _) if fixed_effects => format!("observed Hessian of the {laplace_name} objective in the model's chart coordinates"),
        (RadialMetric::ObservedLaplaceHessian, _) => format!("observed Hessian of the {laplace_name} objective (implicit function theorem) in the model's chart coordinates"),
        (RadialMetric::ObservedAdaptiveGaussHermiteHessian, _) => format!("exact observed Hessian of the {objective_name} objective (implicit function theorem through the adaptive node map) in the model's chart coordinates"),
        (RadialMetric::ExpectedBlockProduct, false) => "ExpectedBlockProduct metric_at (declared expected-information fixed block times the observed Laplace random-effect block) in the model's chart coordinates".to_string(),
        (RadialMetric::ExpectedBlockProduct, true) => "expected block product with variance-component cross terms (the structure's own blockwise expected information, dense across Omega, the occasion/period/group covariances and the residual) in the model's chart coordinates".to_string(),
    };
    let coordinates = field.chart_coordinates().map_err(|e| e.to_string())?;
    let anchor = field.coordinates().map_err(|e| e.to_string())?;
    let natural_names = field.natural_parameter_names().map_err(|e| e.to_string())?;
    let memo = BlockMemo::new(field.block_kind());
    let objective = |c: &[f64]| -> Result<f64, String> {
        match evaluand.kind {
            EvaluandKind::LaplaceContinuousObservedNll
            | EvaluandKind::AdaptiveGaussHermiteObservedNll => {
                let evaluation = field.laplace_evaluation_at(c).map_err(|e| e.to_string())?;
                memo.record(c, &evaluation);
                Ok(evaluation.objective)
            }
            EvaluandKind::MetricLogDeterminant | EvaluandKind::MetricMinEigenvalue => {
                let m = field.metric_values_at(c).map_err(|e| e.to_string())?;
                let eigenvalues = symmetric_spectrum(&m)?;
                let min = eigenvalues.iter().cloned().fold(f64::INFINITY, f64::min);
                if evaluand.kind == EvaluandKind::MetricMinEigenvalue {
                    return Ok(min);
                }
                if min.is_nan() || min <= 0.0 {
                    return Err(format!(
                        "metric is not positive definite (smallest eigenvalue {min:e}); log-determinant undefined"
                    ));
                }
                Ok(eigenvalues.iter().map(|v| math::ln(*v)).sum())
            }
            EvaluandKind::SuppliedObjective | EvaluandKind::SuppliedQuantity => {
                Err("a supplied objective or quantity has no field-built surface".into())
            }
            EvaluandKind::DerivedMetric => {
                let spec = evaluand.derived_metric.as_ref().expect("validated");
                let candidate = field.apply_coordinates(c).map_err(|e| e.to_string())?;
                let report = mantra_engine::derived_metrics::compute_derived_metrics(
                    &candidate,
                    population,
                    &spec.request,
                    policy,
                    model_hash,
                )
                .map_err(|e| e.to_string())?;
                let realisation = report
                    .results
                    .iter()
                    .find(|r| r.subject.0 == spec.subject)
                    .ok_or_else(|| {
                        format!("subject {:?} has no derived-metric result", spec.subject)
                    })?;
                let metric = realisation
                    .metrics
                    .iter()
                    .find(|m| m.id == spec.metric)
                    .ok_or_else(|| format!("metric {:?} missing from the result", spec.metric))?;
                let status = serde_json::to_value(metric.status).map_err(|e| e.to_string())?;
                if status != "ok" {
                    return Err(format!(
                        "derived metric status {status}: no value is reported"
                    ));
                }
                match spec.quantity {
                    DerivedQuantity::Value => metric.value,
                    DerivedQuantity::Time => metric.time,
                }
                .ok_or_else(|| "derived metric reports no such quantity".to_string())
            }
        }
    };
    let natural = |c: &[f64]| field.natural_values_at(c).map_err(|e| e.to_string());
    let gradient = |c: &[f64]| -> Result<Vec<f64>, String> {
        let candidate = field.apply_coordinates(c).map_err(|e| e.to_string())?;
        let (failed, g) = match agq_nodes {
            // The adaptive objective's own exact chart gradient (the closure through the node
            // map), never the Laplace adjoint evaluated at an adaptive surface.
            Some(nodes) => {
                let agq =
                    population_agq_nll_gradient_cached(&candidate, population, policy, nodes, None)
                        .map_err(|e| e.to_string())?;
                (agq.failed_subjects, agq.gradient.gradient.values)
            }
            None => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached(
                    &candidate, population, policy, None,
                )
                .map_err(|e| e.to_string())?;
                (adjoint.failed_subjects, adjoint.gradient.gradient.values)
            }
        };
        if !failed.is_empty() {
            return Err(format!("gradient failed for subjects {failed:?}"));
        }
        if g.len() != c.len() {
            return Err(format!(
                "gradient has {} coordinates but the chart has {}",
                g.len(),
                c.len()
            ));
        }
        Ok(g)
    };
    let metric = |c: &[f64]| -> Result<Vec<Vec<f64>>, String> {
        field.metric_at_values(c).map_err(|e| e.to_string())
    };
    // A structured plan states its latent levels: the conditional-mode wording below is per
    // subject for the plain structure only.
    let structure_prefix = if structured {
        format!("{}; ", field.structure_description())
    } else {
        String::new()
    };
    let context = SurfaceContext {
        anchor_kind: match request.anchor {
            AnchorSpec::Model => "model".into(),
            AnchorSpec::FitReport => "fit_report".into(),
        },
        coordinates,
        plan: Some(plan),
        natural_parameter_names: natural_names,
        anchor,
        gradient_objective: agq_nodes.map(|_| objective_name.clone()),
        objective_name: fixed_effects.then(|| objective_name.clone()),
        evaluand_description: match evaluand.kind {
            EvaluandKind::LaplaceContinuousObservedNll
            | EvaluandKind::AdaptiveGaussHermiteObservedNll
                if fixed_effects =>
            {
                format!(
                    "observed-data {objective_name} population negative log likelihood: the plan \
                     declares no random effect, so every marginal approximation is the likelihood \
                     of its records (issue #389)"
                )
            }
            EvaluandKind::LaplaceContinuousObservedNll => {
                "observed-data LaplaceContinuous population negative log likelihood; \
                subject conditional modes re-solved for every point under the runtime policy"
                    .to_string()
            }
            EvaluandKind::AdaptiveGaussHermiteObservedNll => format!(
                "observed-data {objective_name} population negative log likelihood (the \
                 declared finite-n marginal, not the one-node Laplace term); subject conditional \
                 modes re-solved for every point under the runtime policy"
            ),
            EvaluandKind::MetricLogDeterminant => format!(
                "log-determinant of the full-dimension {metric_description}; not invariant to \
                 reparameterization (a chart change shifts it by the log-Jacobian), so it is only \
                 comparable between points of this chart"
            ),
            EvaluandKind::MetricMinEigenvalue => format!(
                "smallest eigenvalue of the full-dimension {metric_description}; chart-dependent, \
                 negative where the metric is indefinite"
            ),
            EvaluandKind::DerivedMetric => {
                let spec = evaluand.derived_metric.as_ref().expect("validated");
                format!(
                    "#64 derived metric {:?} ({:?}) of subject {:?} for the typical realisation \
                     (random effects exactly zero, no residual noise) of the candidate chart point; \
                     a non-ok metric status is an evaluation_failed row",
                    spec.metric, spec.quantity, spec.subject
                )
            }
            EvaluandKind::SuppliedObjective | EvaluandKind::SuppliedQuantity => String::new(),
        },
        random_effect_treatment: if fixed_effects {
            "none: the plan declares no random effect, so no conditional mode is solved and no \
             integral is taken (issue #389)"
                .to_string()
        } else {
            structure_prefix
            + &match (evaluand.kind, metric_kind) {
            (EvaluandKind::LaplaceContinuousObservedNll, _) => "conditional eta modes solved per subject at each candidate \
                 (no reuse of anchor modes); Laplace log-determinant included exactly"
                .to_string(),
            (EvaluandKind::AdaptiveGaussHermiteObservedNll, _) => format!(
                "conditional eta modes solved per subject at each candidate (no reuse of anchor \
                 modes); the adaptive grid is centred at each mode and scaled by the exact \
                 undamped conditional Hessian ({objective_name})"
            ),
            (EvaluandKind::DerivedMetric, _) => {
                "none: eta fixed at exactly zero for every point (typical realisation)".to_string()
            }
            (_, RadialMetric::ObservedLaplaceHessian) => "observed information: conditional eta modes \
                 solved per subject at each candidate, Hessian of the Laplace objective"
                .to_string(),
            (_, RadialMetric::ObservedAdaptiveGaussHermiteHessian) => format!(
                "observed information: conditional eta modes solved per subject at each \
                 candidate, Hessian of the {objective_name} objective"
            ),
            (_, RadialMetric::ExpectedBlockProduct) => "fixed-effect block expected at eta = 0 (declared \
                 expected information); random-effect block observed at conditional modes solved per \
                 subject at each candidate"
                .to_string(),
        }
        },
        objective: &objective,
        blocks: evaluand.kind.is_nll().then_some(SurfaceBlocks {
            memo: &memo,
            to_model: None,
        }),
        natural: &natural,
        // The adjoint chart gradient is built for the plain structure only; a structured plan has
        // none, so `gradient_activity` is reported as unavailable rather than computed another way.
        gradient: (evaluand.kind.is_nll() && !structured).then_some(&gradient as &Vector),
        metric: evaluand
            .kind
            .is_nll()
            .then_some(&metric as &crate::radial::MetricFn),
        metric_description,
    };
    run(&context)
}

/// Eigenvalues of the symmetrized metric matrix (a metric that is not exactly symmetric to
/// rounding is symmetrized, never silently reinterpreted).
fn symmetric_spectrum(values: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let n = values.len();
    if values.iter().any(|row| row.len() != n) {
        return Err("metric matrix is not square".into());
    }
    let m = nalgebra::DMatrix::from_fn(n, n, |i, j| 0.5 * (values[i][j] + values[j][i]));
    if m.iter().any(|v| !v.is_finite()) {
        return Err("metric matrix has a non-finite entry".into());
    }
    mantra_engine::dense::eigenvalues(&m).map_err(|e| e.to_string())
}

/// The index of `target` among the surface's coordinates; `what` opens the refusal.
pub(crate) fn coordinate_index(
    ctx: &SurfaceContext<'_>,
    what: &str,
    target: &CoordinateTarget,
) -> Result<usize, String> {
    find_coordinate(what, &ctx.coordinates, ctx.plan, target).map_err(said)
}

/// Each declared Morris group with its axes by index.
fn axis_groups(
    ctx: &SurfaceContext<'_>,
    axes: &[ResolvedAxis],
    groups: &[MorrisGroup],
) -> Result<Vec<crate::morris::AxisGroup>, String> {
    groups
        .iter()
        .map(|group| {
            let what = format!("morris group {:?}", group.id);
            let members = group
                .axes
                .iter()
                .map(|target| {
                    let index = coordinate_index(ctx, &what, target)?;
                    axes.iter()
                        .position(|axis| axis.coordinate_index == index)
                        .ok_or_else(|| format!("{what} names {target}, which is not an axis"))
                })
                .collect::<Result<_, String>>()?;
            Ok((group.id.clone(), members))
        })
        .collect()
}

/// A refusal's own sentence.
pub(crate) fn said(error: MantraError) -> String {
    match error {
        MantraError::Validation(text) => text,
        other => other.to_string(),
    }
}

/// Runtime options that never change a value: worker count and previously completed points.
///
/// `resume` is a checkpoint: records from an earlier run of the *same* request. Each is verified
/// against the point the design regenerates for its id (bitwise-equal axis values) and is rejected
/// otherwise, so a checkpoint from a different request, seed or range cannot be spliced in.
///
/// The checkpoint also carries the header its stream was written under. It must equal this run's
/// (same request, objective and anchor); a checkpoint with points but no header cannot be verified
/// and is refused, since the axis values alone cannot tell which objective scored a point.
#[derive(Debug, Clone, Default)]
pub struct ExploreOptions {
    pub threads: Option<usize>,
    pub resume: Vec<PointRecord>,
    pub resume_header: Option<StreamHeader>,
}

pub fn explore_surface(
    request: &ExplorationRequest,
    ctx: &SurfaceContext<'_>,
    lineage: Lineage,
) -> Result<Exploration, String> {
    explore_surface_with(request, ctx, lineage, &ExploreOptions::default())
}

struct Planned {
    point_id: usize,
    grid_index: Vec<usize>,
    replicate: Option<usize>,
    sequence_index: Option<usize>,
    role: Option<String>,
    axis_values: Vec<f64>,
    radial: Option<RadialTag>,
    /// A point the design's curve cannot reach: recorded as a typed failure, never dropped.
    plan_failure: Option<String>,
}

/// The surface's objective at many points at once, each point's value or failure in their order.
/// An error is the whole batch's refusal. Each must be the bits `SurfaceContext::objective` gives.
pub type ObjectiveBatch<'a> =
    dyn Fn(&[Vec<f64>]) -> Result<Vec<Result<f64, String>>, String> + Sync + 'a;

pub fn explore_surface_with(
    request: &ExplorationRequest,
    ctx: &SurfaceContext<'_>,
    lineage: Lineage,
    options: &ExploreOptions,
) -> Result<Exploration, String> {
    explore_surface_in_batches(request, ctx, lineage, options, None)
}

/// [`explore_surface_with`], its points' values taken together from `batch` where one is given
/// (issue #480): the same bytes. A profile is refused by name, since each of its points is a
/// minimization that chooses its own evaluations.
pub fn explore_surface_in_batches(
    request: &ExplorationRequest,
    ctx: &SurfaceContext<'_>,
    lineage: Lineage,
    options: &ExploreOptions,
    batch: Option<&ObjectiveBatch<'_>>,
) -> Result<Exploration, String> {
    request.validate()?;
    let (grid_points, design_label) = match request.design {
        DesignSpec::TensorGrid {
            points_per_axis,
            ref frame,
            ..
        } => (
            Some(points_per_axis),
            match frame {
                None => format!("tensor_grid:{points_per_axis}_per_axis"),
                Some(f) => format!(
                    "tensor_grid:{points_per_axis}_per_axis_by_{}_frames",
                    f.values.numbers().len()
                ),
            },
        ),
        DesignSpec::ScrambledSobol {
            log2_points,
            replicates,
            seed,
            ..
        } => (
            None,
            format!("scrambled_sobol:2^{log2_points}x{replicates}_seed{seed}"),
        ),
        DesignSpec::SaltelliSobol {
            log2_points,
            replicates,
            seed,
            ..
        } => (
            None,
            format!("saltelli_sobol:2^{log2_points}x{replicates}_seed{seed}"),
        ),
        DesignSpec::Morris {
            scheme,
            trajectories,
            seed,
            ..
        } => (
            None,
            match scheme {
                MorrisScheme::Trajectory { levels, jump } => format!(
                    "morris:trajectory_{levels}_levels_jump_{jump}x{trajectories}_seed{seed}"
                ),
                MorrisScheme::Radial => format!("morris:radial_x{trajectories}_seed{seed}"),
            },
        ),
        DesignSpec::FisherRadial {
            ref radii,
            directions,
            curve,
            ..
        } => (
            None,
            format!(
                "fisher_radial:{}_radii_{directions:?}_{curve:?}",
                radii.len()
            ),
        ),
    };
    let mut axes = Vec::new();
    for spec in &request.axes {
        let index = coordinate_index(ctx, "an axis", &spec.target)?;
        let coordinate = &ctx.coordinates[index];
        let anchor_value = ctx.anchor[index];
        let (min, max) = match spec.range {
            Some(range) => {
                let [min, max] = range.both_sides(coordinate, anchor_value).map_err(said)?;
                (min, max)
            }
            // fisher_radial: the extent is a radius, not a box.
            None => (anchor_value, anchor_value),
        };
        let values = match grid_points {
            Some(n) => (0..n)
                .map(|k| min + (max - min) * k as f64 / (n - 1) as f64)
                .collect(),
            None => Vec::new(),
        };
        axes.push(ResolvedAxis {
            coordinate: coordinate.label.clone(),
            target: Some(coordinate.target.clone()),
            coordinate_index: index,
            chart: coordinate.chart_name().into(),
            anchor_value,
            min,
            max,
            values,
        });
    }
    // A frame coordinate (issue #361) is planned and held as the slowest axis, so every rule for a
    // scanned coordinate holds it; it is split back out of the points before they are written.
    let framed = match &request.design {
        DesignSpec::TensorGrid {
            frame: Some(frame), ..
        } => {
            let index = coordinate_index(ctx, "the frame", &frame.target)?;
            let coordinate = &ctx.coordinates[index];
            let values = frame.values.resolve(coordinate).map_err(said)?;
            let (lo, hi) = values
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(*v), b.max(*v))
                });
            axes.insert(
                0,
                ResolvedAxis {
                    coordinate: coordinate.label.clone(),
                    target: Some(coordinate.target.clone()),
                    coordinate_index: index,
                    chart: coordinate.chart_name().into(),
                    anchor_value: ctx.anchor[index],
                    min: lo,
                    max: hi,
                    values,
                },
            );
            true
        }
        _ => false,
    };
    for (i, a) in axes.iter().enumerate() {
        if axes[..i]
            .iter()
            .any(|b| b.coordinate_index == a.coordinate_index)
        {
            return Err("axes must name distinct coordinates".into());
        }
    }
    let profile = match &request.nuisance_treatment {
        NuisanceTreatment::HeldAtAnchor | NuisanceTreatment::MaterializedPoint { .. } => None,
        NuisanceTreatment::Profiled { profile } => Some(profile.clone()),
    };
    // The point the unscanned coordinates are held at: the anchor, or a caller-stated point in
    // which every nuisance coordinate is named exactly once.
    let mut held_base = ctx.anchor.clone();
    if let NuisanceTreatment::MaterializedPoint { values } = &request.nuisance_treatment {
        let mut seen = vec![false; ctx.coordinates.len()];
        for v in values {
            let index = coordinate_index(ctx, "materialized_point", &v.target)?;
            if axes.iter().any(|a| a.coordinate_index == index) {
                return Err(format!(
                    "materialized_point names {}, which is a scanned axis, not a nuisance coordinate",
                    v.target
                ));
            }
            if seen[index] {
                return Err(format!(
                    "materialized_point names {} more than once",
                    v.target
                ));
            }
            seen[index] = true;
            held_base[index] = v
                .value
                .resolve(&ctx.coordinates[index])
                .map_err(|error| format!("materialized_point: {}", said(error)))?;
        }
        let missing: Vec<String> = ctx
            .coordinates
            .iter()
            .enumerate()
            .filter(|(i, _)| !seen[*i] && !axes.iter().any(|a| a.coordinate_index == *i))
            .map(|(_, c)| c.target.to_string())
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "materialized_point must state every non-scanned coordinate; missing {}",
                missing.join(", ")
            ));
        }
    }

    let mut chart_bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); ctx.coordinates.len()];
    if let Some(p) = &profile {
        for b in &p.bounds {
            let index = coordinate_index(ctx, "a profile bound", &b.target)?;
            if axes.iter().any(|a| a.coordinate_index == index) {
                return Err(format!(
                    "profile bound on {}, which is a scanned axis, not a nuisance coordinate",
                    b.target
                ));
            }
            let [lo, hi] = b
                .range
                .sides(&ctx.coordinates[index], ctx.anchor[index])
                .map_err(|error| format!("profile bound: {}", said(error)))?;
            chart_bounds[index] = (lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY));
        }
    }

    // Extra profile starts: nuisance overrides on top of the anchor, validated like bounds.
    let mut extra_starts: Vec<(String, Vec<(usize, f64)>)> = Vec::new();
    if let Some(p) = &profile {
        if !(p.start_agreement_tolerance.is_finite() && p.start_agreement_tolerance >= 0.0) {
            return Err("start_agreement_tolerance must be finite and non-negative".into());
        }
        for st in &p.extra_starts {
            if st.label.is_empty() || st.label == "primary" {
                return Err("an extra start needs a non-empty label other than \"primary\"".into());
            }
            if extra_starts.iter().any(|(l, _)| l == &st.label) {
                return Err(format!("duplicate extra start label {:?}", st.label));
            }
            let mut overrides = Vec::new();
            for v in &st.values {
                let index = coordinate_index(ctx, &format!("start {:?}", st.label), &v.target)?;
                if axes.iter().any(|a| a.coordinate_index == index) {
                    return Err(format!(
                        "start {:?} names {}, which is a scanned axis, not a nuisance coordinate",
                        st.label, v.target
                    ));
                }
                if overrides.iter().any(|(i, _)| *i == index) {
                    return Err(format!("start {:?}: {} is repeated", st.label, v.target));
                }
                let value = v
                    .value
                    .resolve(&ctx.coordinates[index])
                    .map_err(|error| format!("start {:?}: {}", st.label, said(error)))?;
                overrides.push((index, value));
            }
            extra_starts.push((st.label.clone(), overrides));
        }
    }

    // The design as a list of stable, independently regenerable points.
    let mut radial_plan: Option<crate::radial::RadialPlan> = None;
    let planned: Vec<Planned> = match request.design {
        DesignSpec::TensorGrid { .. } => {
            let total: usize = axes.iter().map(|a| a.values.len()).product();
            (0..total)
                .map(|point_id| {
                    // Row-major, last axis fastest: a stable id -> grid index map (a frame
                    // coordinate, first, slowest).
                    let mut rem = point_id;
                    let mut grid_index = vec![0; axes.len()];
                    for a in (0..axes.len()).rev() {
                        let radix = axes[a].values.len();
                        grid_index[a] = rem % radix;
                        rem /= radix;
                    }
                    let axis_values = grid_index
                        .iter()
                        .zip(&axes)
                        .map(|(&k, axis)| axis.values[k])
                        .collect();
                    Planned {
                        point_id,
                        grid_index,
                        replicate: None,
                        sequence_index: None,
                        role: None,
                        axis_values,
                        radial: None,
                        plan_failure: None,
                    }
                })
                .collect()
        }
        DesignSpec::Morris {
            scheme,
            trajectories,
            seed,
            ref groups,
            ..
        } => {
            let names: Vec<String> = axes.iter().map(|a| a.coordinate.clone()).collect();
            crate::morris::plan(
                &names,
                &axis_groups(ctx, &axes, groups)?,
                &scheme,
                trajectories,
                seed,
            )?
            .into_iter()
            .enumerate()
            .map(|(point_id, point)| Planned {
                point_id,
                grid_index: Vec::new(),
                replicate: Some(point.trajectory),
                sequence_index: Some(point.step),
                role: Some(point.role),
                radial: None,
                plan_failure: None,
                axis_values: point
                    .unit
                    .iter()
                    .zip(&axes)
                    .map(|(u, axis)| axis.min + (axis.max - axis.min) * u)
                    .collect(),
            })
            .collect()
        }
        DesignSpec::ScrambledSobol {
            log2_points,
            replicates,
            seed,
            ..
        } => {
            let n = 1usize << log2_points;
            let mut out = Vec::with_capacity(n * replicates);
            for r in 0..replicates {
                let sobol = ScrambledSobol::new(axes.len(), seed, r as u64, true)?;
                for i in 0..n {
                    let u = sobol.point(i as u64);
                    out.push(Planned {
                        point_id: r * n + i,
                        grid_index: Vec::new(),
                        replicate: Some(r),
                        sequence_index: Some(i),
                        role: None,
                        radial: None,
                        plan_failure: None,
                        axis_values: u
                            .iter()
                            .zip(&axes)
                            .map(|(u, axis)| axis.min + (axis.max - axis.min) * u)
                            .collect(),
                    });
                }
            }
            out
        }
        DesignSpec::SaltelliSobol {
            log2_points,
            replicates,
            seed,
            ..
        } => {
            let d = axes.len();
            let n = 1usize << log2_points;
            let block = n * (d + 2);
            let scale = |u: &[f64]| -> Vec<f64> {
                u.iter()
                    .zip(&axes)
                    .map(|(u, axis)| axis.min + (axis.max - axis.min) * u)
                    .collect()
            };
            let mut out = Vec::with_capacity(block * replicates);
            for r in 0..replicates {
                // One 2d-dimensional scrambled sequence per replicate: A is its first d columns
                // and B the last d, so the pair is jointly a net (separate scrambles that reuse a
                // sequence index are *not* independent and bias the indices).
                let seq = ScrambledSobol::new(2 * d, seed, r as u64, true)?;
                for sub in 0..d + 2 {
                    for i in 0..n {
                        let u = seq.point(i as u64);
                        let (ua, ub) = (u[..d].to_vec(), u[d..].to_vec());
                        let (u, role) = match sub {
                            0 => (ua, "A".to_string()),
                            1 => (ub, "B".to_string()),
                            k => {
                                let mut u = ua;
                                u[k - 2] = ub[k - 2];
                                (u, format!("AB:{}", axes[k - 2].coordinate))
                            }
                        };
                        out.push(Planned {
                            point_id: r * block + sub * n + i,
                            grid_index: Vec::new(),
                            replicate: Some(r),
                            sequence_index: Some(i),
                            role: Some(role),
                            radial: None,
                            plan_failure: None,
                            axis_values: scale(&u),
                        });
                    }
                }
            }
            out
        }
        DesignSpec::FisherRadial {
            ref radii,
            directions,
            curve,
            ..
        } => {
            let metric = ctx
                .metric
                .ok_or("fisher_radial needs a surface that provides a metric")?;
            let idx: Vec<usize> = axes.iter().map(|a| a.coordinate_index).collect();
            let names: Vec<String> = axes.iter().map(|a| a.coordinate.clone()).collect();
            let plan = crate::radial::plan(
                radii,
                directions,
                curve,
                profile.is_some(),
                &names,
                &idx,
                &ctx.coordinates,
                &ctx.anchor,
                metric,
            )?;
            radial_plan = Some(plan);
            radial_plan
                .as_ref()
                .expect("just set")
                .points
                .iter()
                .enumerate()
                .map(|(point_id, p)| Planned {
                    point_id,
                    grid_index: Vec::new(),
                    replicate: None,
                    sequence_index: None,
                    role: None,
                    axis_values: p.axis_values.clone(),
                    radial: Some(p.tag.clone()),
                    plan_failure: p.failure.clone(),
                })
                .collect()
        }
    };
    let total = planned.len();
    let want_gradient = request.summaries.iter().any(|s| {
        matches!(
            s,
            SummarySpec::GradientActivity { .. } | SummarySpec::GridDifferential { .. }
        )
    });
    if want_gradient && ctx.gradient.is_none() {
        return Err(
            "gradient_activity and grid_differential need a surface that provides a gradient; the \
             adjoint chart gradient exists only for a plan without occasion/period or group \
             random-effect levels"
                .into(),
        );
    }

    let header = StreamHeader {
        schema_version: POINT_STREAM_HEADER_SCHEMA.into(),
        request_sha256: canonical_request_sha256(request)?,
        marginal_approximation: request.marginal_approximation.resolve(),
        objective_name: ctx.objective_name.clone(),
        anchor_kind: ctx.anchor_kind.clone(),
        anchor_coordinates: ctx.anchor.clone(),
    };
    match &options.resume_header {
        Some(recorded) => recorded.check_matches(&header)?,
        None if !options.resume.is_empty() => {
            return Err(
                "the resume stream has no header, so the request, objective and anchor that \
                 produced it cannot be verified; re-run it to write one"
                    .into(),
            )
        }
        None => {}
    }

    let mut checkpoint: std::collections::HashMap<usize, &PointRecord> = Default::default();
    for record in &options.resume {
        let plan = planned.get(record.point_id).ok_or_else(|| {
            format!(
                "resume point {} is outside this request's design",
                record.point_id
            )
        })?;
        // A written point carries its frame as an index, the planned one as a leading value.
        let written: Vec<f64> = match (framed, record.frame_index) {
            (true, Some(k)) => std::iter::once(axes[0].values.get(k).copied().unwrap_or(f64::NAN))
                .chain(record.axis_values.iter().copied())
                .collect(),
            _ => record.axis_values.clone(),
        };
        let same = plan.axis_values.len() == written.len()
            && plan
                .axis_values
                .iter()
                .zip(&written)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !same || checkpoint.insert(record.point_id, record).is_some() {
            return Err(format!(
                "resume point {} does not match the point this request generates (different request, seed or range, or a duplicate)",
                record.point_id
            ));
        }
    }

    let profile_settings = profile.clone();
    if batch.is_some() && profile_settings.is_some() {
        return Err(
            "a profile has no batch of points: each is a minimization that chooses its own \
             evaluations"
                .into(),
        );
    }
    let at_axes = |plan: &Planned| {
        let mut start = held_base.clone();
        for (axis, value) in axes.iter().zip(&plan.axis_values) {
            start[axis.coordinate_index] = *value;
        }
        start
    };
    // The values of a batch, by point; a point outside it is evaluated on its own.
    let mut values: Vec<Option<Result<f64, String>>> = vec![None; planned.len()];
    if let Some(batch) = batch {
        let asked: Vec<usize> = planned
            .iter()
            .filter(|p| p.plan_failure.is_none() && !checkpoint.contains_key(&p.point_id))
            .map(|p| p.point_id)
            .collect();
        let points: Vec<Vec<f64>> = asked.iter().map(|&id| at_axes(&planned[id])).collect();
        for (id, value) in asked.into_iter().zip(batch(&points)?) {
            values[id] = Some(value);
        }
    }
    let evaluate =
        |plan: &Planned, start_hint: Option<&Vec<f64>>| -> (PointRecord, Option<Vec<f64>>) {
            if let Some(reason) = &plan.plan_failure {
                return (
                    PointRecord {
                        point_id: plan.point_id,
                        grid_index: plan.grid_index.clone(),
                        frame_index: None,
                        replicate: plan.replicate,
                        sequence_index: plan.sequence_index,
                        role: plan.role.clone(),
                        axis_values: plan.axis_values.clone(),
                        status: PointStatus::EvaluationFailed,
                        value: None,
                        coordinates: None,
                        natural_values: None,
                        gradient_max_norm: None,
                        iterations: 0,
                        evaluations: 0,
                        failure: Some(reason.clone()),
                        axis_gradient: None,
                        gradient_failure: None,
                        start_fallback: None,
                        starts: Vec::new(),
                        multi_start_disagreement: None,
                        radial: plan.radial.clone(),
                        unconverged_blocks: Vec::new(),
                    },
                    None,
                );
            }
            let anchor_start = at_axes(plan);
            let warm_start = match (&profile_settings, start_hint) {
                (Some(p), Some(w)) if p.warm_start => {
                    let mut start = w.clone();
                    for (axis, value) in axes.iter().zip(&plan.axis_values) {
                        start[axis.coordinate_index] = *value;
                    }
                    Some(start)
                }
                _ => None,
            };
            let mut start_fallback: Option<String> = None;
            let profile_from = |start: &[f64], p: &ProfilePolicy| -> Result<ProfileRun, String> {
                let mut free = vec![true; start.len()];
                for axis in &axes {
                    free[axis.coordinate_index] = false;
                }
                minimize(
                    ctx.objective,
                    start,
                    &free,
                    &chart_bounds,
                    &MinimizeSettings {
                        max_iterations: p.max_iterations,
                        gradient_tolerance: p.gradient_tolerance,
                        finite_difference_step: p.finite_difference_step,
                    },
                )
                .map(|r| {
                    (
                        r.x,
                        r.value,
                        r.gradient_max_norm,
                        r.iterations,
                        r.evaluations,
                        r.converged,
                        r.at_bound,
                    )
                })
            };
            let primary = match &profile_settings {
                None => values[plan.point_id]
                    .clone()
                    .unwrap_or_else(|| (ctx.objective)(&anchor_start))
                    .map(|value| (anchor_start.clone(), value, 0.0, 0, 1, true, false)),
                Some(p) => match warm_start {
                    None => profile_from(&anchor_start, p),
                    Some(warm) => match profile_from(&warm, p) {
                        Ok(done) => Ok(done),
                        Err(reason) => {
                            // A neighbour's optimum that no longer evaluates must not fail this point
                            // when the anchor start can; the fallback is recorded, never silent.
                            start_fallback = Some(format!("warm start failed: {reason}"));
                            profile_from(&anchor_start, p).map(|mut done| {
                                done.4 += 1;
                                done
                            })
                        }
                    },
                },
            };
            // Multi-start: the primary start plus every extra start, each to its own optimum.
            let mut starts: Vec<StartOutcome> = Vec::new();
            let mut multi_start_disagreement: Option<bool> = None;
            let outcome = match (&profile_settings, extra_starts.is_empty()) {
                (Some(p), false) => {
                    let mut runs: Vec<(String, Result<ProfileRun, String>)> =
                        vec![("primary".into(), primary)];
                    for (label, overrides) in &extra_starts {
                        let mut start = anchor_start.clone();
                        for (index, value) in overrides {
                            start[*index] = *value;
                        }
                        runs.push((label.clone(), profile_from(&start, p)));
                    }
                    // Converged (free or at a bound) beats not converged; then the lowest value;
                    // ties go to the earlier start.
                    let rank = |r: &ProfileRun| (!r.5, r.1);
                    let mut best: Option<usize> = None;
                    for (i, (_, run)) in runs.iter().enumerate() {
                        if let Ok(r) = run {
                            let better = best.is_none_or(|b| {
                                let cur = runs[b].1.as_ref().expect("best is ok");
                                rank(r) < rank(cur)
                            });
                            if better {
                                best = Some(i);
                            }
                        }
                    }
                    let converged_values: Vec<f64> = runs
                        .iter()
                        .filter_map(|(_, r)| r.as_ref().ok())
                        .filter(|r| r.5)
                        .map(|r| r.1)
                        .collect();
                    if converged_values.len() >= 2 {
                        let lo = converged_values
                            .iter()
                            .cloned()
                            .fold(f64::INFINITY, f64::min);
                        let hi = converged_values
                            .iter()
                            .cloned()
                            .fold(f64::NEG_INFINITY, f64::max);
                        multi_start_disagreement = Some(hi - lo > p.start_agreement_tolerance);
                    } else {
                        multi_start_disagreement = Some(false);
                    }
                    for (i, (label, run)) in runs.iter().enumerate() {
                        starts.push(match run {
                            Ok(r) => StartOutcome {
                                label: label.clone(),
                                status: if r.5 && r.6 {
                                    "at_bound"
                                } else if r.5 {
                                    "converged"
                                } else {
                                    "not_converged"
                                }
                                .into(),
                                value: Some(r.1),
                                gradient_max_norm: Some(r.2),
                                iterations: r.3,
                                evaluations: r.4,
                                failure: None,
                                selected: best == Some(i),
                            },
                            Err(e) => StartOutcome {
                                label: label.clone(),
                                status: "evaluation_failed".into(),
                                value: None,
                                gradient_max_norm: None,
                                iterations: 0,
                                evaluations: 0,
                                failure: Some(e.clone()),
                                selected: false,
                            },
                        });
                    }
                    match best {
                        Some(i) => runs.swap_remove(i).1,
                        None => runs.swap_remove(0).1,
                    }
                }
                _ => primary,
            };
            let (axis_gradient, gradient_failure) = match (&outcome, want_gradient) {
                (Ok((x, ..)), true) => match (ctx.gradient.expect("checked"))(x) {
                    Ok(g) => (
                        Some(
                            axes.iter()
                                .map(|a| g[a.coordinate_index])
                                .collect::<Vec<_>>(),
                        ),
                        None,
                    ),
                    Err(e) => (None, Some(e)),
                },
                _ => (None, None),
            };
            let base = |status,
                        value,
                        coordinates,
                        natural_values,
                        gradient_max_norm,
                        iterations,
                        evaluations,
                        failure,
                        unconverged_blocks| {
                PointRecord {
                    point_id: plan.point_id,
                    grid_index: plan.grid_index.clone(),
                    frame_index: None,
                    replicate: plan.replicate,
                    sequence_index: plan.sequence_index,
                    role: plan.role.clone(),
                    axis_values: plan.axis_values.clone(),
                    status,
                    value,
                    coordinates,
                    natural_values,
                    gradient_max_norm,
                    iterations,
                    evaluations,
                    failure,
                    axis_gradient: axis_gradient.clone(),
                    gradient_failure: gradient_failure.clone(),
                    start_fallback: start_fallback.clone(),
                    starts: starts.clone(),
                    multi_start_disagreement,
                    radial: plan.radial.clone(),
                    unconverged_blocks,
                }
            };
            match outcome {
                Ok((x, value, gnorm, iterations, evaluations, converged, at_bound)) => (
                    base(
                        if converged && at_bound {
                            PointStatus::ProfileAtBound
                        } else if converged {
                            PointStatus::Evaluated
                        } else {
                            PointStatus::ProfileNotConverged
                        },
                        Some(value),
                        Some(x.clone()),
                        (ctx.natural)(&x).ok(),
                        profile_settings.as_ref().map(|_| gnorm),
                        iterations,
                        evaluations,
                        None,
                        ctx.blocks
                            .map_or_else(Vec::new, |blocks| blocks.unconverged_at(&x)),
                    ),
                    Some(x),
                ),
                Err(failure) => (
                    base(
                        PointStatus::EvaluationFailed,
                        None,
                        None,
                        None,
                        None,
                        0,
                        0,
                        Some(failure),
                        Vec::new(),
                    ),
                    None,
                ),
            }
        };

    let points: Vec<PointRecord> = if grid_points.is_some() {
        // A grid is walked in order so a profile may warm start from its neighbour; warm starts
        // are a performance policy and the values are order invariant (tested).
        let mut warm: Option<Vec<f64>> = None;
        let mut out = Vec::with_capacity(total);
        // Issue #76: the grid's points done; space-filling points are counted by `map_outer`.
        let points_done = mantra_exec::progress::counter(
            mantra_exec::progress::Unit::Axis(mantra_exec::Axis::Point),
            Some(planned.len()),
        );
        for plan in &planned {
            if let Some(done) = checkpoint.get(&plan.point_id) {
                out.push((*done).clone());
                points_done.tick();
                continue;
            }
            let (record, x) = mantra_exec::progress::nested(|| evaluate(plan, warm.as_ref()));
            // Only a converged optimum may seed a neighbour: a non-converged iterate can sit in a
            // degenerate region where the objective no longer evaluates (#247).
            if matches!(
                record.status,
                PointStatus::Evaluated | PointStatus::ProfileAtBound
            ) && x.is_some()
            {
                warm = x;
            }
            out.push(record);
            points_done.tick();
        }
        out
    } else {
        // Space-filling points are independent: every point starts from the anchor, so the value
        // of a point cannot depend on which worker ran it or what ran before. Results are collected
        // by stable id. Points are the outer axis (each is an objective evaluation or a profile
        // optimization, parallel in its own right), so they run on independent workers.
        mantra_exec::map_outer(
            mantra_exec::Axis::Point,
            options.threads.map(|n| n.max(1)),
            planned.len(),
            |index| {
                let plan = &planned[index];
                match checkpoint.get(&plan.point_id) {
                    Some(done) => (*done).clone(),
                    None => evaluate(plan, None).0,
                }
            },
        )
        .map_err(|e| e.to_string())?
    };

    let failed = points
        .iter()
        .filter(|p| p.status == PointStatus::EvaluationFailed)
        .count();
    let denominators = Denominators {
        requested: total,
        attempted: points.len(),
        successful: points.len() - failed,
        failed,
        profile_not_converged: points
            .iter()
            .filter(|p| p.status == PointStatus::ProfileNotConverged)
            .count(),
        profile_at_bound: points
            .iter()
            .filter(|p| p.status == PointStatus::ProfileAtBound)
            .count(),
        multi_start_disagreement: points
            .iter()
            .filter(|p| p.multi_start_disagreement == Some(true))
            .count(),
        unconverged_points: points
            .iter()
            .filter(|p| !p.unconverged_blocks.is_empty())
            .count(),
    };

    let (anchor_nll, anchor_failure) = match (ctx.objective)(&ctx.anchor) {
        Ok(v) => (Some(v), None),
        Err(e) => (None, Some(e)),
    };
    let anchor_unconverged = match (ctx.blocks, anchor_nll) {
        (Some(blocks), Some(_)) => blocks.unconverged_at(&ctx.anchor),
        _ => Vec::new(),
    };
    // The record of the evaluations behind the reported values: the anchor's and each point's
    // (issue #283), read from the points themselves so a resumed point counts as it was run.
    let block_evaluations = ctx.blocks.and_then(|blocks| {
        let per_evaluation = blocks
            .memo
            .blocks
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut evaluations = mantra_information::BlockEvaluations::default();
        if anchor_nll.is_some() {
            evaluations.record_unconverged(per_evaluation, &anchor_unconverged);
        }
        for point in points.iter().filter(|point| point.value.is_some()) {
            evaluations.record_unconverged(per_evaluation, &point.unconverged_blocks);
        }
        let reported: Vec<mantra_information::BlockEvaluation> = anchor_unconverged
            .iter()
            .map(|block| mantra_information::BlockEvaluation::of_search(block, false))
            .collect();
        mantra_information::block_evaluations::report(
            &evaluations,
            blocks.memo.kind,
            per_evaluation,
            &reported,
            mantra_information::BlockReader::Exploration,
        )
    });
    let mut summaries = Vec::new();
    for spec in &request.summaries {
        match spec {
            SummarySpec::ProfileConfidenceSet { evaluand, level } => {
                summaries.push(confidence_set(
                    evaluand,
                    *level,
                    &axes,
                    &points,
                    anchor_nll,
                    matches!(request.design, DesignSpec::TensorGrid { .. }),
                )?);
            }
            SummarySpec::SobolIndices {
                evaluand,
                bootstrap,
            } => {
                let DesignSpec::SaltelliSobol {
                    log2_points,
                    replicates,
                    ..
                } = request.design
                else {
                    unreachable!("validated")
                };
                summaries.push(SummaryResult::SobolIndices(sobol_indices(
                    evaluand,
                    &axes,
                    &points,
                    1usize << log2_points,
                    replicates,
                    bootstrap.as_ref(),
                )));
            }
            SummarySpec::GradientActivity { evaluand } => {
                summaries.push(SummaryResult::GradientActivity(gradient_activity(
                    evaluand,
                    &axes,
                    &points,
                    profile.is_some(),
                    ctx.gradient_objective.as_deref(),
                )?));
            }
            SummarySpec::GridDifferential { evaluand } => {
                // A frame coordinate is stepped, not scanned: the gradient is kept over the
                // scanned axes, as the point table writes it.
                let scanned = &axes[usize::from(framed)..];
                summaries.push(SummaryResult::GridDifferential(grid_differential(
                    evaluand,
                    scanned,
                    &points,
                    profile.is_some(),
                    ctx.gradient_objective.as_deref(),
                )));
            }
            SummarySpec::Projections { evaluand, bins } => {
                summaries.push(SummaryResult::Projections(crate::projections::projections(
                    evaluand,
                    *bins,
                    &axes,
                    &points,
                    profile.is_some(),
                )));
            }
            SummarySpec::MorrisElementaryEffects {
                evaluand,
                bootstrap,
            } => {
                let DesignSpec::Morris {
                    scheme,
                    trajectories,
                    ref groups,
                    ..
                } = request.design
                else {
                    unreachable!("validated")
                };
                let names: Vec<String> = axes.iter().map(|a| a.coordinate.clone()).collect();
                let ranges: Vec<[f64; 2]> = axes.iter().map(|a| [a.min, a.max]).collect();
                let units: Vec<Vec<f64>> = points
                    .iter()
                    .map(|p| {
                        p.axis_values
                            .iter()
                            .zip(&axes)
                            .map(|(v, a)| (v - a.min) / (a.max - a.min))
                            .collect()
                    })
                    .collect();
                summaries.push(SummaryResult::MorrisElementaryEffects(
                    crate::morris::summary(
                        evaluand,
                        &names,
                        &ranges,
                        &axis_groups(ctx, &axes, groups)?,
                        &scheme,
                        trajectories,
                        &points,
                        &units,
                        bootstrap.as_ref(),
                    ),
                ));
            }
            SummarySpec::FisherRadialAudit { evaluand } => {
                let DesignSpec::FisherRadial {
                    ref radii, curve, ..
                } = request.design
                else {
                    unreachable!("validated")
                };
                let plan = radial_plan.as_ref().expect("fisher_radial plans first");
                summaries.push(SummaryResult::FisherRadialAudit(crate::radial::audit(
                    crate::radial::AuditInput {
                        evaluand,
                        curve_label: format!("{curve:?}"),
                        metric_description: format!(
                            "{}; restricted to the axes as {}",
                            ctx.metric_description,
                            if profile.is_some() {
                                "the Schur complement over the profiled nuisance coordinates"
                            } else {
                                "the sub-block with the other coordinates held at the anchor"
                            }
                        ),
                        coordinates: axes.iter().map(|a| a.coordinate.clone()).collect(),
                        radii,
                        plan_labels: plan.labels.clone(),
                        plan_vectors: plan.vectors.clone(),
                        plan_metric: plan.metric.clone(),
                        plan_block: plan.held_block.clone(),
                        max_drift: plan.max_drift,
                    },
                    &points,
                )));
            }
        }
    }

    // The frame coordinate leaves the points' axes for an index of its own, and the report's axes
    // for `frame_axis`.
    let mut points = points;
    let frame_axis = if framed {
        // A point resumed from a checkpoint was written split already.
        for point in points.iter_mut().filter(|p| p.frame_index.is_none()) {
            point.frame_index = Some(point.grid_index.remove(0));
            point.axis_values.remove(0);
            if let Some(g) = point.axis_gradient.as_mut() {
                g.remove(0);
            }
        }
        Some(axes.remove(0))
    } else {
        None
    };
    let ndjson = point_table_ndjson(&header, &points)?;
    let report = ExplorationReport {
        schema_version: SURFACE_EXPLORATION_REPORT_SCHEMA.into(),
        lineage,
        anchor: AnchorRecord {
            kind: ctx.anchor_kind.clone(),
            coordinates: ctx.anchor.clone(),
            natural_values: (ctx.natural)(&ctx.anchor).unwrap_or_default(),
            value: anchor_nll,
            failure: anchor_failure,
            unconverged_blocks: anchor_unconverged,
        },
        coordinate_labels: labels_of(&ctx.coordinates),
        natural_parameter_names: ctx.natural_parameter_names.clone(),
        axes,
        nuisance_treatment: match &request.nuisance_treatment {
            NuisanceTreatment::HeldAtAnchor => "held_at_anchor".into(),
            NuisanceTreatment::Profiled { .. } => "profiled".into(),
            NuisanceTreatment::MaterializedPoint { .. } => "materialized_point".into(),
        },
        random_effect_treatment: ctx.random_effect_treatment.clone(),
        evaluands: request
            .evaluands
            .iter()
            .map(|e| EvaluandRecord {
                id: e.id.clone(),
                kind: serde_json::to_value(e.kind)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default(),
                description: ctx.evaluand_description.clone(),
            })
            .collect(),
        design: design_label,
        denominators,
        summaries,
        point_table: PointTableRecord {
            filename: "points.ndjson".into(),
            point_schema: POINT_TABLE_SCHEMA.into(),
            rows: points.len(),
            sha256: format!("{:x}", Sha256::digest(ndjson.as_bytes())),
        },
        block_evaluations,
        frame_axis,
    };
    Ok(Exploration {
        report,
        header,
        points,
    })
}

/// SHA-256 of the request's canonical JSON (sorted keys), independent of the file's formatting.
fn canonical_request_sha256(request: &ExplorationRequest) -> Result<String, String> {
    let value = serde_json::to_value(request).map_err(|e| e.to_string())?;
    let bytes = serde_json_canonicalizer::to_vec(&value).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

/// The point table as NDJSON: the header line, then one row per point.
pub fn point_table_ndjson(header: &StreamHeader, points: &[PointRecord]) -> Result<String, String> {
    let mut out = serde_json::to_string(&StreamHeaderLine {
        stream_header: header.clone(),
    })
    .map_err(|e| e.to_string())?;
    out.push('\n');
    for p in points {
        out.push_str(&serde_json::to_string(p).map_err(|e| e.to_string())?);
        out.push('\n');
    }
    Ok(out)
}

fn sobol_indices(
    evaluand: &str,
    axes: &[ResolvedAxis],
    points: &[PointRecord],
    n: usize,
    replicates: usize,
    bootstrap: Option<&BootstrapSpec>,
) -> SobolIndicesResult {
    let d = axes.len();
    let block = n * (d + 2);
    let names: Vec<String> = axes.iter().map(|a| a.coordinate.clone()).collect();
    let value = |id: usize| points[id].value;
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut ab: Vec<Vec<Option<f64>>> = vec![Vec::new(); d];
    let mut per_replicate = Vec::new();
    let mut raw = Vec::new();
    for r in 0..replicates {
        let at = |sub: usize| (0..n).map(move |i| r * block + sub * n + i);
        let ra: Vec<Option<f64>> = at(0).map(value).collect();
        let rb: Vec<Option<f64>> = at(1).map(value).collect();
        let rab: Vec<Vec<Option<f64>>> = (0..d).map(|k| at(2 + k).map(value).collect()).collect();
        per_replicate.push(pick_freeze(&ra, &rb, &rab));
        raw.push((ra.clone(), rb.clone(), rab.clone()));
        a.extend(ra);
        b.extend(rb);
        for (acc, v) in ab.iter_mut().zip(rab) {
            acc.extend(v);
        }
    }
    let rows_complete = per_replicate
        .iter()
        .flatten()
        .map(|r| r.rows_complete)
        .sum();
    SobolIndicesResult {
        evaluand: evaluand.into(),
        estimator: "saltelli_2010_first_order; jansen_total; replicate_mean".into(),
        measure: "independent_uniform_on_chart_box".into(),
        replicates,
        points_per_matrix: n,
        rows_total: n * replicates,
        rows_complete,
        selection_conditioning: "objective indices use only rows whose A, B and every AB point \
            evaluated; they are conditional on evaluation success. The failure_indicator block \
            uses every row"
            .into(),
        clipping_policy: "raw replicate-mean estimates are reported; *_clipped copies are \
            clamped to [0, 1] and `clipped` flags any difference (estimator noise, not a \
            feature of the surface)"
            .into(),
        variance: mean_variance(&per_replicate),
        indices: {
            let mut indices = aggregate(&names, &per_replicate);
            if let Some(b) = bootstrap {
                let (first, total) =
                    crate::sensitivity::bootstrap_intervals(&raw, b.resamples, b.seed, b.level);
                for (i, ix) in indices.iter_mut().enumerate() {
                    ix.first_order_interval = first[i];
                    ix.total_interval = total[i];
                }
            }
            indices
        },
        bootstrap: bootstrap.map(|b| BootstrapRecord {
            resamples: b.resamples,
            seed: b.seed,
            level: b.level,
            method: "percentile bootstrap of the replicate-mean index; complete rows resampled \
                with replacement within each replicate"
                .into(),
        }),
        failure_indicator: failure_indicator(&names, &a, &b, &ab, n),
    }
}

/// What the retained gradient is, in words: the objective it differentiates and where;
/// `unconverged` says, on a profiled surface, what the summary does with a point whose nuisance
/// optimization did not converge.
fn gradient_description(objective: Option<&str>, profiled: bool, unconverged: &str) -> String {
    match (objective, profiled) {
        (None, true) => format!(
            "axis components of the exact implicit-adjoint chart gradient of the observed \
             LaplaceContinuous objective at each point's profiled nuisance optimum: by the \
             envelope theorem the gradient of the profile ({unconverged})"
        ),
        (None, false) => "exact implicit-adjoint chart gradient of the observed LaplaceContinuous \
         objective at held-at-anchor nuisance coordinates, restricted to the scanned axes"
            .to_string(),
        (Some(name), true) => format!(
            "axis components of the exact chart gradient of the observed {name} objective \
             (the implicit closure through the adaptive node map) at each point's profiled \
             nuisance optimum: by the envelope theorem the gradient of the profile \
             ({unconverged})"
        ),
        (Some(name), false) => format!(
            "exact chart gradient of the observed {name} objective (the implicit closure \
             through the adaptive node map) at held-at-anchor nuisance coordinates, \
             restricted to the scanned axes"
        ),
    }
}

/// The `grid_differential` summary: what each point's retained gradient is, and the counts of
/// the points that have none.
fn grid_differential(
    evaluand: &str,
    scanned: &[ResolvedAxis],
    points: &[PointRecord],
    profiled: bool,
    objective: Option<&str>,
) -> GridDifferentialResult {
    let failed = |p: &&PointRecord| p.status == PointStatus::EvaluationFailed || p.value.is_none();
    GridDifferentialResult {
        evaluand: evaluand.into(),
        gradient: gradient_description(
            objective,
            profiled,
            "a point whose nuisance optimization did not converge keeps its gradient, which is \
             not the profile's",
        ),
        coordinates: scanned.iter().map(|a| a.coordinate.clone()).collect(),
        points_total: points.len(),
        points_with_gradient: points
            .iter()
            .filter(|p| !failed(p) && p.axis_gradient.is_some())
            .count(),
        points_gradient_failed: points
            .iter()
            .filter(|p| !failed(p) && p.axis_gradient.is_none())
            .count(),
        points_failed: points.iter().filter(failed).count(),
        points_not_converged: points
            .iter()
            .filter(|p| p.status == PointStatus::ProfileNotConverged)
            .count(),
    }
}

fn gradient_activity(
    evaluand: &str,
    axes: &[ResolvedAxis],
    points: &[PointRecord],
    profiled: bool,
    objective: Option<&str>,
) -> Result<GradientActivityResult, String> {
    let d = axes.len();
    // An envelope gradient is only the profile's gradient at a nuisance optimum: a point that did
    // not converge is excluded from the matrix and counted separately.
    let not_converged = points
        .iter()
        .filter(|p| p.status == PointStatus::ProfileNotConverged)
        .count();
    let used: Vec<(&PointRecord, &Vec<f64>)> = points
        .iter()
        .filter(|p| p.status != PointStatus::ProfileNotConverged)
        .filter_map(|p| match (p.value, &p.axis_gradient) {
            (Some(_), Some(g)) => Some((p, g)),
            _ => None,
        })
        .collect();
    if used.is_empty() {
        return Err("no point has both an objective value and a gradient".into());
    }
    let n = used.len() as f64;
    let mut c = nalgebra::DMatrix::<f64>::zeros(d, d);
    for (_, g) in &used {
        for i in 0..d {
            for j in 0..d {
                c[(i, j)] += g[i] * g[j] / n;
            }
        }
    }
    // Descending values, `vectors[k]` the unit eigenvector of `values[k]`.
    let eig = mantra_engine::dense::eigen(&c).map_err(|e| e.to_string())?;
    let order: Vec<usize> = (0..d).collect();
    let values: Vec<f64> = used.iter().filter_map(|(p, _)| p.value).collect();
    let mean = values.iter().sum::<f64>() / n;
    let value_variance = (used.len() > 1)
        .then(|| values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0));
    Ok(GradientActivityResult {
        evaluand: evaluand.into(),
        measure: "scrambled Sobol' points, independent uniform on the chart box".into(),
        gradient: gradient_description(
            objective,
            profiled,
            "a point whose nuisance optimization did not converge is excluded",
        ),
        points_not_converged: not_converged,
        coordinates: axes.iter().map(|a| a.coordinate.clone()).collect(),
        points_total: points.len(),
        points_used: used.len(),
        points_gradient_failed: points
            .iter()
            .filter(|p| {
                p.status != PointStatus::ProfileNotConverged
                    && p.value.is_some()
                    && p.axis_gradient.is_none()
            })
            .count(),
        matrix: (0..d)
            .map(|i| (0..d).map(|j| c[(i, j)]).collect())
            .collect(),
        eigenvalues: order.iter().map(|&k| eig.values[k]).collect(),
        eigenvectors: order.iter().map(|&k| eig.vectors[k].clone()).collect(),
        dgsm: axes
            .iter()
            .enumerate()
            .map(|(i, a)| DgsmEntry {
                coordinate: a.coordinate.clone(),
                nu: c[(i, i)],
                total_index_upper_bound: value_variance.filter(|v| *v > 0.0).map(|v| {
                    (a.max - a.min).powi(2) * c[(i, i)] / (std::f64::consts::PI.powi(2) * v)
                }),
            })
            .collect(),
        value_variance,
    })
}

fn confidence_set(
    evaluand: &str,
    level: f64,
    axes: &[ResolvedAxis],
    points: &[PointRecord],
    anchor_nll: Option<f64>,
    grid: bool,
) -> Result<SummaryResult, String> {
    let df = axes.len();
    let threshold = 0.5 * chi_square_quantile(level, df)?;
    let grid_min = points
        .iter()
        .filter_map(|p| p.value)
        .fold(f64::INFINITY, f64::min);
    if !grid_min.is_finite() {
        return Err("no successful point: the confidence set is undefined".into());
    }
    let (reference_minimum, source) = match anchor_nll {
        Some(a) if a < grid_min => (a, "anchor_objective"),
        _ if grid => (grid_min, "grid_minimum"),
        // A space-filling design rarely contains the optimum, so its minimum can sit above the
        // true one and the set read from it is too large: the source says so.
        _ => (grid_min, "design_minimum_may_exceed_true_minimum"),
    };
    let evaluated: Vec<&PointRecord> = points.iter().filter(|p| p.value.is_some()).collect();
    let in_set = |p: &PointRecord| p.value.is_some_and(|v| v - reference_minimum <= threshold);
    let points_in_set = evaluated.iter().filter(|p| in_set(p)).count();
    let (mut lower, mut upper, mut lo_end, mut hi_end) = (None, None, None, None);
    if df == 1 && grid {
        let xs: Vec<(f64, Option<f64>)> =
            points.iter().map(|p| (p.axis_values[0], p.value)).collect();
        let argmin = xs
            .iter()
            .enumerate()
            .filter_map(|(i, (_, v))| v.map(|v| (i, v)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .expect("grid min exists");
        let g = |i: usize| xs[i].1.map(|v| v - reference_minimum - threshold);
        let cross = |from: usize, step: isize| -> (Option<f64>, bool) {
            let mut i = from as isize;
            loop {
                let j = i + step;
                if j < 0 || j as usize >= xs.len() {
                    return (None, true);
                }
                let (a, b) = (g(i as usize), g(j as usize));
                if let (Some(a), Some(b)) = (a, b) {
                    if b > 0.0 && a <= 0.0 {
                        let t = a / (a - b);
                        let (xa, xb) = (xs[i as usize].0, xs[j as usize].0);
                        return (Some(xa + t * (xb - xa)), false);
                    }
                }
                i = j;
            }
        };
        let (l, le) = cross(argmin, -1);
        let (u, ue) = cross(argmin, 1);
        lower = l;
        upper = u;
        lo_end = Some(le);
        hi_end = Some(ue);
    }
    Ok(SummaryResult::ProfileConfidenceSet {
        evaluand: evaluand.into(),
        level,
        calibration: "wilks_chi_square".into(),
        degrees_of_freedom: df,
        threshold,
        reference_minimum,
        reference_minimum_source: source.into(),
        points_in_set,
        points_evaluated: evaluated.len(),
        lower_crossing: lower,
        upper_crossing: upper,
        range_ended_before_lower_crossing: lo_end,
        range_ended_before_upper_crossing: hi_end,
    })
}

/// Chi-square quantile (`mantra_model::chi_square::quantile`), with the explorer's string errors.
pub fn chi_square_quantile(level: f64, df: usize) -> Result<f64, String> {
    mantra_model::chi_square::quantile(level, df).map_err(|error| error.to_string())
}
