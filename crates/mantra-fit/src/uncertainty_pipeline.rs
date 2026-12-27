//! The orchestration every geometric parameter-uncertainty report shares (issue #231): the ridge
//! escalation that makes the selected metric a metric, its inversion to a coordinate covariance,
//! the delta-method pushforward, the tangent draws and their dOFV assessment, and the summaries
//! built from them.
//!
//! A latent structure supplies a metric field (a [`MetricFieldAdapter`]) and keeps its own
//! request, report, qualification and provenance types, schema ids, validation and fit
//! qualification; nothing here merges those.

use crate::chart_units::ChartUnit;
use crate::geometric_uncertainty::{
    affine_draw, connection_corrected_draw, standard_normal_draws, ParameterDerivation,
    ParameterPoint,
};
use crate::metric_spectrum::{
    regularize, MetricOutcome, MetricSpectrum, RegularizedMatrix, StationaryReference,
};
use crate::uncertainty::{
    covariance_summary, d_ofv_qualification, delta_covariance, empirical_matrix_summary,
    inverse_metric, scale_summary, validate_fit_structure, DofvQualification,
    DofvQualificationPolicy, DrawConstruction, DrawCounts, DrawQualification, MatrixSummary,
    MetricRegularizationPolicy, ScaleSummary, UncertaintyDraw, UncertaintyDrawRequest,
};
use mantra_data::{EventKind, SegmentedPopulation};
use mantra_information::block_evaluations::{
    BlockEvaluation, BlockEvaluationReport, BlockEvaluations, BlockKind, BlockReader,
    ObjectiveEvaluation,
};
use mantra_information::classify_record_state;
use mantra_manifolds::{LeviCivitaConnection, MetricTensor};
use mantra_model::{ExecutableModelPlan, ModelPackage, ScientificModel};
use mantra_types::{Diagnostic, Result, Status};
use std::collections::BTreeMap;

pub(crate) const COVARIANCE_APPROXIMATION: &str = "coordinate covariance is the inverse selected \
metric; natural covariance is its first-order Jacobian delta-method pushforward";

/// What the shared summaries read from a natural-parameter descriptor; each structure keeps its
/// own descriptor type (they differ in the kind enum, and the eta-only one carries more).
pub(crate) trait DescriptorView {
    fn parameter(&self) -> &str;
    fn lower_bound(&self) -> Option<f64>;
    fn upper_bound(&self) -> Option<f64>;
    fn percent_rse_meaningful(&self) -> bool;
    /// How the entry is derived, where it is not simply a coordinate's own (issue #325: a held
    /// parameter or cell, a parameter relation's dependent); `None` for one that owns a coordinate.
    fn derivation(&self) -> Option<&ParameterDerivation>;
}

/// A descriptor's derivation field, which the eta-only report always writes and the structured
/// ones write only where an entry does not own its coordinate.
pub(crate) trait DerivationField {
    fn as_derivation(&self) -> Option<&ParameterDerivation>;
}

impl DerivationField for ParameterDerivation {
    fn as_derivation(&self) -> Option<&ParameterDerivation> {
        Some(self)
    }
}

impl DerivationField for Option<ParameterDerivation> {
    fn as_derivation(&self) -> Option<&ParameterDerivation> {
        self.as_ref()
    }
}

macro_rules! impl_descriptor_view {
    ($($descriptor:ty),+ $(,)?) => {$(
        impl $crate::uncertainty_pipeline::DescriptorView for $descriptor {
            fn parameter(&self) -> &str {
                &self.parameter
            }
            fn lower_bound(&self) -> Option<f64> {
                self.lower_bound
            }
            fn upper_bound(&self) -> Option<f64> {
                self.upper_bound
            }
            fn percent_rse_meaningful(&self) -> bool {
                self.percent_rse_meaningful
            }
            fn derivation(&self) -> Option<&$crate::geometric_uncertainty::ParameterDerivation> {
                $crate::uncertainty_pipeline::DerivationField::as_derivation(&self.derivation)
            }
        }
    )+};
}
pub(crate) use impl_descriptor_view;

/// A declared metric over a fitted model's coordinate chart, as the pipeline uses it.
pub(crate) trait MetricFieldAdapter {
    type Descriptor: Clone + DescriptorView;

    fn coordinates(&self) -> Result<Vec<f64>>;
    /// One name per coordinate, in `coordinates()` order.
    fn coordinate_names(&self) -> Result<Vec<String>>;
    /// The field's metric before its ridge, with the unit of each coordinate (its `metric_at`
    /// is this with the ridge applied, then factored).
    fn unregularized_metric_at(&self, coordinates: &[f64]) -> Result<(Matrix, Vec<ChartUnit>)>;
    fn connection(&self, metric_derivative_step: f64) -> Result<LeviCivitaConnection>;
    /// The objective at `coordinates` and what its evaluation says of each Laplace block.
    fn laplace_evaluation_at(&self, coordinates: &[f64]) -> Result<ObjectiveEvaluation>;
    /// What one of the field's Laplace blocks is.
    fn block_kind(&self) -> BlockKind;
    fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint>;
    fn natural_parameter_descriptors(&self) -> Result<Vec<Self::Descriptor>>;
    /// What the field's metric at `coordinates` (`values`, read in `units`) is measured against
    /// (issue #297): an observed Hessian's reference; `None` for a metric with no mode search or
    /// gradient in it.
    fn stationary_reference(
        &self,
        _coordinates: &[f64],
        _values: &[Vec<f64>],
        _units: &[ChartUnit],
    ) -> Result<Option<StationaryReference>> {
        Ok(None)
    }
}

macro_rules! impl_metric_field_adapter {
    ($field:ty, $descriptor:ty) => {
        $crate::uncertainty_pipeline::impl_metric_field_adapter!(@impl $field, $descriptor, {});
    };
    // A field whose metric may be an observed Hessian, measured against its reference (issue #297).
    ($field:ty, $descriptor:ty, stationary_reference) => {
        $crate::uncertainty_pipeline::impl_metric_field_adapter!(@impl $field, $descriptor, {
            fn stationary_reference(
                &self,
                coordinates: &[f64],
                values: &[Vec<f64>],
                units: &[$crate::chart_units::ChartUnit],
            ) -> mantra_types::Result<Option<$crate::metric_spectrum::StationaryReference>> {
                <$field>::stationary_reference(self, coordinates, values, units)
            }
        });
    };
    (@impl $field:ty, $descriptor:ty, { $($extra:tt)* }) => {
        impl $crate::uncertainty_pipeline::MetricFieldAdapter for $field {
            type Descriptor = $descriptor;

            fn coordinates(&self) -> mantra_types::Result<Vec<f64>> {
                <$field>::coordinates(self)
            }
            fn coordinate_names(&self) -> mantra_types::Result<Vec<String>> {
                $crate::uncertainty_pipeline::IntoNames::into_names(<$field>::parameter_names(self))
            }
            fn unregularized_metric_at(
                &self,
                coordinates: &[f64],
            ) -> mantra_types::Result<(Vec<Vec<f64>>, Vec<$crate::chart_units::ChartUnit>)> {
                <$field>::unregularized_metric_at(self, coordinates)
            }
            fn connection(
                &self,
                metric_derivative_step: f64,
            ) -> mantra_types::Result<mantra_manifolds::LeviCivitaConnection> {
                <$field>::connection(self, metric_derivative_step)
            }
            fn laplace_evaluation_at(
                &self,
                coordinates: &[f64],
            ) -> mantra_types::Result<mantra_information::ObjectiveEvaluation> {
                <$field>::laplace_evaluation_at(self, coordinates)
            }
            fn block_kind(&self) -> mantra_information::BlockKind {
                <$field>::block_kind(self)
            }
            fn parameter_point_at(
                &self,
                coordinates: &[f64],
            ) -> mantra_types::Result<$crate::geometric_uncertainty::ParameterPoint> {
                <$field>::parameter_point_at(self, coordinates)
            }
            fn natural_parameter_descriptors(&self) -> mantra_types::Result<Vec<$descriptor>> {
                <$field>::natural_parameter_descriptors(self)
            }
            $($extra)*
        }
    };
}
pub(crate) use impl_metric_field_adapter;

type Matrix = Vec<Vec<f64>>;

/// A field's coordinate names, whichever way its `parameter_names` returns them.
pub(crate) trait IntoNames {
    fn into_names(self) -> Result<Vec<String>>;
}

impl IntoNames for Vec<String> {
    fn into_names(self) -> Result<Vec<String>> {
        Ok(self)
    }
}

impl IntoNames for Result<Vec<String>> {
    fn into_names(self) -> Result<Vec<String>> {
        self
    }
}

/// The field a report's covariance is read from, the metric it factored at the fitted point,
/// the relative ridge it took, and what the metric was before the ridge (issue #106).
pub(crate) struct RegularizedField<F> {
    pub(crate) field: F,
    pub(crate) metric: MetricTensor,
    pub(crate) ridge: f64,
    pub(crate) spectrum: MetricSpectrum,
    /// The metric at the fitted point before any ridge, with its chart units: what a
    /// prior-informed report's posterior curvature adds the prior to (issue #202).
    pub(crate) unregularized: Matrix,
    pub(crate) units: Vec<ChartUnit>,
}

/// [`escalate_ridge_shaped`] of the field's own metric.
pub(crate) fn escalate_ridge<F: MetricFieldAdapter>(
    regularization: &MetricRegularizationPolicy,
    operator: impl FnOnce(&F) -> String,
    build: impl FnMut(f64) -> Result<F>,
) -> Result<RegularizedField<F>> {
    escalate_ridge_shaped(regularization, operator, build, |_| {})
}

/// Builds the field unregularized and factors its metric at the fitted point, after `shape`,
/// with no ridge and then at each declared relative ridge (`metric_spectrum::regularize`). The
/// metric is evaluated once: the ridge is applied to it, never to a re-evaluation. The field the
/// report draws from is rebuilt at the ridge that factored (the ridge is part of what a field
/// declares) unless that ridge is zero. `operator` names the metric in the spectrum and in its
/// errors.
pub(crate) fn escalate_ridge_shaped<F: MetricFieldAdapter>(
    regularization: &MetricRegularizationPolicy,
    operator: impl FnOnce(&F) -> String,
    mut build: impl FnMut(f64) -> Result<F>,
    shape: impl Fn(&mut Matrix),
) -> Result<RegularizedField<F>> {
    // The Monte Carlo metric's record starts with this report (issue #283).
    crate::metric_blocks::take_monte_carlo_block_record();
    let unregularized = build(0.0)?;
    let coordinates = unregularized.coordinates()?;
    let (mut values, units) = unregularized.unregularized_metric_at(&coordinates)?;
    let mut reference = unregularized.stationary_reference(&coordinates, &values, &units)?;
    shape(&mut values);
    if let Some(reference) = &mut reference {
        shape(&mut reference.values);
    }
    let unregularized_values = values.clone();
    let RegularizedMatrix {
        metric,
        ridge,
        spectrum,
    } = regularize(
        &operator(&unregularized),
        unregularized.coordinate_names()?,
        values,
        &units,
        reference.as_ref(),
        regularization.initial_relative_ridge,
        regularization.multiplier,
        regularization.maximum_attempts,
    )?;
    let field = if ridge == 0.0 {
        unregularized
    } else {
        build(ridge)?
    };
    Ok(RegularizedField {
        field,
        metric,
        ridge,
        spectrum,
        unregularized: unregularized_values,
        units,
    })
}

/// Recompiles a fitted model with the held declaration its result carries re-applied (`None` for
/// a structured fitter that reads none: the group fitters so far, issue #325): validates the
/// package and that the fit has its structure, and returns the source and fitted semantic hashes
/// with the fitted plan.
///
/// Issue #60, Stage 2: the recompiled plan needs its own classify-then-bind pass for
/// series-backed covariates, a provable no-op for every model that reads no covariate.
pub(crate) fn compile_unheld_fit(
    package: &ModelPackage,
    fitted: &ScientificModel,
    held: Option<&mantra_model::held::HeldParameterRequest>,
    population: &SegmentedPopulation,
) -> Result<(String, String, ExecutableModelPlan)> {
    package.validate()?;
    validate_fit_structure(&package.scientific_model, fitted, held)?;

    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fitted.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let model = fitted_package.compile()?;
    let model =
        mantra_engine::covariates::bind_series_backed_covariates(model, &population.declarations)?;
    // The hold the fit ran under is re-applied, never dropped: a report of the held fit with its
    // held parameters free would put a standard error on a number nothing estimated.
    let model = match held {
        Some(request) => {
            let resolved = mantra_model::held::resolve_held_parameters(
                &fitted_package.scientific_model,
                request,
            )?;
            model.with_held_parameters(&resolved)?
        }
        None => model,
    };
    Ok((source_model_hash, fitted_model_hash, model))
}

/// The tangent draws of one report and what their objectives showed.
pub(crate) struct DrawPhase {
    pub(crate) draws: Vec<UncertaintyDraw>,
    pub(crate) successful_points: Vec<ParameterPoint>,
    d_ofv_values: Vec<f64>,
    below_fitted_objective: usize,
    /// Of the dOFV values, the ones read at a mode search that stopped short, at the draw or at
    /// the fitted point it is compared with (issue #283).
    unconverged_draws: usize,
    /// What every objective evaluation said of its blocks, the fitted point's included.
    blocks: BlockEvaluations,
    /// What the fitted point's evaluation said of them; empty where dOFV is not assessed.
    fitted_blocks: Vec<BlockEvaluation>,
}

/// Draws from the tangent Gaussian of `metric` at `coordinates` (affine or connection-corrected),
/// maps every draw to a parameter point and, when dOFV is assessed, evaluates its objective
/// against the fitted one. A draw that cannot be mapped or evaluated is kept as a failed draw.
pub(crate) fn simulate_draws<F: MetricFieldAdapter>(
    field: &F,
    metric: &MetricTensor,
    coordinates: &[f64],
    draw_request: Option<&UncertaintyDrawRequest>,
    assess_d_ofv: bool,
) -> Result<DrawPhase> {
    let base = assess_d_ofv
        .then(|| field.laplace_evaluation_at(coordinates))
        .transpose()?;
    let base_objective = base.as_ref().map(|base| base.objective);
    // A dOFV is read at a stopped-short search where either of its two objectives is.
    let base_unconverged = base.as_ref().is_some_and(|base| !base.is_quiet());
    let mut blocks = BlockEvaluations::default();
    let fitted_blocks = base.map_or_else(Vec::new, |base| base.blocks);
    blocks.record(fitted_blocks.iter().cloned());
    let mut unconverged_draws = 0;
    let connection = match draw_request.map(|draws| draws.construction) {
        Some(DrawConstruction::ConnectionAware) => {
            Some(field.connection(draw_request.unwrap().metric_derivative_step)?)
        }
        _ => None,
    };
    let normals = draw_request.map_or_else(Vec::new, |draws| {
        standard_normal_draws(draws.seed, draws.count, coordinates.len())
    });
    let mut draws = Vec::with_capacity(normals.len());
    let mut successful_points = Vec::new();
    let mut d_ofv_values = Vec::new();
    let mut below_fitted_objective = 0;
    // Issue #76: the draws done, failed ones included.
    let draws_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::Axis(mantra_exec::Axis::Draw),
        Some(normals.len()),
    );
    for (index, normal) in normals.into_iter().enumerate() {
        let construction = draw_request.unwrap().construction;
        let outcome = match (construction, &connection) {
            (DrawConstruction::Affine, _) => affine_draw(coordinates, metric, &normal, 1.0),
            (DrawConstruction::ConnectionAware, Some(connection)) => {
                connection_corrected_draw(coordinates, metric, connection, &normal, 1.0)
            }
            (DrawConstruction::ConnectionAware, None) => unreachable!(),
            (DrawConstruction::SamplingImportanceResampling, _) => {
                unreachable!("rejected by request validation")
            }
        }
        .and_then(|draw_coordinates| {
            let point = field.parameter_point_at(&draw_coordinates)?;
            let evaluation = assess_d_ofv
                .then(|| field.laplace_evaluation_at(&draw_coordinates))
                .transpose()?;
            Ok((point, evaluation))
        });
        match outcome {
            Ok((point, evaluation)) => {
                let objective = evaluation.as_ref().map(|evaluation| evaluation.objective);
                let unconverged_blocks = evaluation
                    .as_ref()
                    .map_or_else(Vec::new, ObjectiveEvaluation::unconverged_blocks);
                let delta = objective
                    .zip(base_objective)
                    .map(|(value, base)| value - base);
                if let Some(delta) = delta {
                    below_fitted_objective += usize::from(delta < -1e-8);
                    unconverged_draws +=
                        usize::from(base_unconverged || !unconverged_blocks.is_empty());
                    d_ofv_values.push(2.0 * delta);
                }
                if let Some(evaluation) = evaluation {
                    blocks.record(evaluation.blocks);
                }
                draws.push(UncertaintyDraw {
                    draw: index,
                    status: Status::Ok,
                    standard_normal: normal,
                    coordinates: Some(point.coordinates.clone()),
                    natural_values: Some(point.natural_values.clone()),
                    objective,
                    delta_objective: delta,
                    d_ofv: delta.map(|value| 2.0 * value),
                    error: None,
                    unconverged_blocks,
                });
                successful_points.push(point);
            }
            Err(error) => draws.push(UncertaintyDraw {
                draw: index,
                status: Status::Failed,
                standard_normal: normal,
                coordinates: None,
                natural_values: None,
                objective: None,
                delta_objective: None,
                d_ofv: None,
                error: Some(error.to_string()),
                unconverged_blocks: Vec::new(),
            }),
        }
        draws_done.tick();
    }
    Ok(DrawPhase {
        draws,
        successful_points,
        d_ofv_values,
        below_fitted_objective,
        unconverged_draws,
        blocks,
        fitted_blocks,
    })
}

impl DrawPhase {
    /// No draws and no dOFV: what a report with no factored metric to draw from has.
    pub(crate) fn none() -> Self {
        Self {
            draws: Vec::new(),
            successful_points: Vec::new(),
            d_ofv_values: Vec::new(),
            below_fitted_objective: 0,
            unconverged_draws: 0,
            blocks: BlockEvaluations::default(),
            fitted_blocks: Vec::new(),
        }
    }

    pub(crate) fn counts(&self, draw_request: Option<&UncertaintyDrawRequest>) -> DrawCounts {
        let requested = draw_request.map_or(0, |draws| draws.count);
        DrawCounts {
            requested,
            evaluated: requested,
            successful: self.successful_points.len(),
            failed: requested - self.successful_points.len(),
        }
    }

    pub(crate) fn coordinate_rows(&self) -> Vec<Vec<f64>> {
        self.successful_points
            .iter()
            .map(|point| point.coordinates.clone())
            .collect()
    }

    pub(crate) fn natural_rows(&self) -> Vec<Vec<f64>> {
        self.successful_points
            .iter()
            .map(|point| point.natural_values.clone())
            .collect()
    }

    pub(crate) fn d_ofv_qualification(
        &self,
        policy: Option<&DofvQualificationPolicy>,
        dimension: usize,
    ) -> Option<DofvQualification> {
        policy.map(|policy| {
            d_ofv_qualification(
                &self.d_ofv_values,
                dimension,
                policy,
                self.below_fitted_objective,
                self.unconverged_draws,
            )
        })
    }

    /// What the objective evaluations said of their blocks, with the fitted point as the point
    /// reported: nothing where every search converged (issue #283).
    pub(crate) fn block_evaluations(&self, kind: BlockKind) -> Option<BlockEvaluationReport> {
        mantra_information::block_evaluations::report(
            &self.blocks,
            kind,
            self.fitted_blocks.len(),
            &self.fitted_blocks,
            BlockReader::UncertaintyDraws,
        )
    }
}

pub(crate) fn draw_qualification(
    counts: &DrawCounts,
    draw_request: Option<&UncertaintyDrawRequest>,
) -> Option<DrawQualification> {
    draw_request.map(|draw_request| {
        let failure_fraction = counts.failed as f64 / counts.requested as f64;
        DrawQualification {
            failure_fraction,
            maximum_failure_fraction: draw_request.maximum_failure_fraction,
            failure_fraction_adequate: failure_fraction <= draw_request.maximum_failure_fraction,
            failures_excluded: false,
        }
    })
}

/// A report is qualified when its fit is, its metric factored with no ridge and full numerical
/// rank (issue #106), and
/// every enabled draw and dOFV condition holds.
pub(crate) fn qualified(
    fit_qualified: bool,
    metric: MetricOutcome,
    draws: Option<&DrawQualification>,
    d_ofv: Option<&DofvQualification>,
) -> bool {
    fit_qualified
        && metric.qualifies()
        && draws.is_none_or(|draws| draws.failure_fraction_adequate)
        && d_ofv.is_none_or(|d_ofv| {
            d_ofv.cdf_adequate && d_ofv.below_fitted_objective == 0 && d_ofv.unconverged_draws == 0
        })
}

/// The warning a report that is not qualified carries, then the one naming a metric that did
/// not factor unregularized (issue #106), then the record of its blocks' searches and of the
/// Monte Carlo metric's replicates (issue #283), which are there whether or not the report is
/// qualified.
pub(crate) fn unqualified_diagnostics(
    qualified: bool,
    code: &str,
    message: &str,
    spectrum: &MetricSpectrum,
    block_evaluations: Option<&BlockEvaluationReport>,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    if !qualified {
        diagnostics.push(Diagnostic {
            code: code.into(),
            status: Status::Warning,
            message: message.into(),
            context: BTreeMap::new(),
        });
    }
    diagnostics.extend(spectrum.diagnostic());
    if let Some(record) = block_evaluations {
        diagnostics.extend(mantra_information::block_evaluations::diagnostics(record));
    }
    if let Some(record) = crate::metric_blocks::take_monte_carlo_block_record() {
        diagnostics.extend(mantra_information::block_evaluations::diagnostics(&record));
    }
    diagnostics
}

/// The finding that an expected-information metric counted censored records as if their values
/// had been reported, or `None` when it counted none.
///
/// The metric weights a record by its likelihood's `E[-d2 log f / d pred2]` over every value the
/// record could have taken, whatever its limits, so a record below its limit carries a reported
/// value's information and the covariance is too small. A report built on such a metric is not
/// qualified. A plan whose metric is a Monte Carlo score outer product reads no such weight, but
/// it simulates only the records that were censored against a limit, so a record that was reported
/// could never have been below it: that expectation is over one realized pattern, and such a
/// report is not qualified either. Declared `observation_limits` (issue #51) replace both. SIR only
/// proposes from the metric and weights by the censored likelihood, so it does not ask.
pub(crate) fn censored_records_finding(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Option<Diagnostic> {
    let (mut scored, mut censored, mut subjects) = (0_usize, 0_usize, 0_usize);
    for subject in &population.subjects {
        let before = censored;
        for record in &subject.events {
            let (_, informative) = classify_record_state(&record.event);
            scored += usize::from(informative);
            censored += usize::from(matches!(
                record.event,
                EventKind::CensoredObservation { .. }
                    | EventKind::AggregateObservation { value: None, .. }
            ));
        }
        subjects += usize::from(censored > before);
    }
    let monte_carlo = model.uses_monte_carlo_information();
    (censored > 0).then(|| Diagnostic {
        code: if monte_carlo {
            "censoring_limits_undeclared"
        } else {
            "censored_records_counted_as_reported"
        }
        .into(),
        status: Status::Warning,
        message: if monte_carlo {
            format!(
                "the metric is a Monte Carlo expected information in which only the {censored} of \
                 {scored} scored records that were censored, in {subjects} subject(s), carry a \
                 limit: a record that was reported is never simulated below one, so the \
                 expectation is over this data set's pattern and the report is not qualified; \
                 declare the limits (observation_limits, issue #51)"
            )
        } else {
            format!(
                "the metric is an expected information that gives a censored record the weight of \
                 a reported value: {censored} of {scored} scored records, in {subjects} \
                 subject(s), are censored, so the covariance is too small, by more the larger that \
                 share, and the report is not qualified; declare the limits the records were \
                 reported under (observation_limits, issue #51) for the expected information of \
                 the reported records"
            )
        },
        context: BTreeMap::from([
            ("censored_records".into(), censored.to_string()),
            ("scored_records".into(), scored.to_string()),
            (
                "subjects_with_censored_records".into(),
                subjects.to_string(),
            ),
        ]),
    })
}

pub(crate) fn draw_approximation(draw_request: Option<&UncertaintyDrawRequest>) -> Option<String> {
    draw_request.map(|draws| {
        match draws.construction {
            DrawConstruction::Affine => "tangent Gaussian with affine coordinate retraction",
            DrawConstruction::ConnectionAware => {
                "second-order Levi-Civita connection correction to the tangent Gaussian; not a \
                 Riemannian normal distribution"
            }
            DrawConstruction::SamplingImportanceResampling => {
                unreachable!("rejected by request validation")
            }
        }
        .into()
    })
}

pub(crate) fn sampling_stream(draw_request: Option<&UncertaintyDrawRequest>) -> Option<String> {
    draw_request.map(|_| "KeyedRng(seed, draw, __population__, tangent_standard_normal)".into())
}

pub(crate) fn d_ofv_assessment(enabled: bool) -> String {
    d_ofv_assessment_for(enabled, mantra_model::LAPLACE_CONTINUOUS_NAME)
}

/// [`d_ofv_assessment`] for a fit whose declared objective is `objective` (issue #252): the draws
/// are scored under the objective the fit optimized, and the report says which.
pub(crate) fn d_ofv_assessment_for(enabled: bool, objective: &str) -> String {
    if enabled {
        format!(
            "enabled: every successful draw is evaluated under {objective} and compared with the \
             fitted objective"
        )
    } else {
        format!("disabled: no per-draw {objective} objective evaluations")
    }
}

/// The four matrix summaries of a report: the analytic coordinate and natural covariances, and
/// the empirical ones of the successful draws when draws were requested.
pub(crate) struct MatrixSummaries {
    pub(crate) coordinate: MatrixSummary,
    pub(crate) natural: MatrixSummary,
    pub(crate) draw_coordinate: Option<MatrixSummary>,
    pub(crate) draw_natural: Option<MatrixSummary>,
}

pub(crate) fn matrix_summaries(
    coordinate_names: Vec<String>,
    natural_names: Vec<String>,
    coordinate_covariance: Vec<Vec<f64>>,
    natural_covariance: Vec<Vec<f64>>,
    draws: &DrawPhase,
    draws_requested: bool,
) -> MatrixSummaries {
    let coordinate_rows = draws.coordinate_rows();
    let natural_rows = draws.natural_rows();
    MatrixSummaries {
        coordinate: covariance_summary(
            coordinate_names.clone(),
            "inverse selected metric in the declared coordinate chart",
            coordinate_covariance,
        ),
        natural: covariance_summary(
            natural_names.clone(),
            "first-order Jacobian delta-method pushforward of inverse selected metric",
            natural_covariance,
        ),
        draw_coordinate: draws_requested
            .then(|| empirical_matrix_summary(coordinate_names, &coordinate_rows)),
        draw_natural: draws_requested
            .then(|| empirical_matrix_summary(natural_names, &natural_rows)),
    }
}

/// Everything a report on a square chart (one natural parameter per coordinate) computes between
/// its metric and its own report type.
pub(crate) struct UncertaintyRun<D> {
    pub(crate) fitted_point: ParameterPoint,
    pub(crate) parameters: Vec<D>,
    pub(crate) parameter_names: Vec<String>,
    pub(crate) coordinate_covariance: Vec<Vec<f64>>,
    pub(crate) natural_covariance: Vec<Vec<f64>>,
    pub(crate) draws: DrawPhase,
    pub(crate) counts: DrawCounts,
    pub(crate) draw_qualification: Option<DrawQualification>,
    pub(crate) d_ofv: Option<DofvQualification>,
    pub(crate) block_evaluations: Option<BlockEvaluationReport>,
}

pub(crate) fn run_uncertainty<F: MetricFieldAdapter>(
    field: &F,
    metric: &MetricTensor,
    draw_request: Option<&UncertaintyDrawRequest>,
    d_ofv_policy: Option<&DofvQualificationPolicy>,
) -> Result<UncertaintyRun<F::Descriptor>> {
    let coordinates = field.coordinates()?;
    let fitted_point = field.parameter_point_at(&coordinates)?;
    let parameters = field.natural_parameter_descriptors()?;
    let parameter_names = parameters
        .iter()
        .map(|descriptor| descriptor.parameter().to_owned())
        .collect::<Vec<_>>();
    let coordinate_covariance = inverse_metric(metric)?;
    let natural_covariance =
        delta_covariance(&fitted_point.natural_jacobian, &coordinate_covariance);
    let draws = simulate_draws(
        field,
        metric,
        &coordinates,
        draw_request,
        d_ofv_policy.is_some(),
    )?;
    let counts = draws.counts(draw_request);
    let draw_qualification = draw_qualification(&counts, draw_request);
    let d_ofv = draws.d_ofv_qualification(d_ofv_policy, coordinates.len());
    let block_evaluations = draws.block_evaluations(field.block_kind());
    Ok(UncertaintyRun {
        fitted_point,
        parameters,
        parameter_names,
        coordinate_covariance,
        natural_covariance,
        draws,
        counts,
        draw_qualification,
        d_ofv,
        block_evaluations,
    })
}

/// One parameter's summary on a square chart: its descriptor, the coordinate-scale and
/// natural-scale summaries, and the relative standard error where the natural scale is a ratio
/// scale.
pub(crate) struct SquareSummary<D> {
    pub(crate) descriptor: D,
    /// `None` for a trailing entry with no coordinate, a parameter relation's dependent (issue
    /// #98).
    pub(crate) coordinate: Option<ScaleSummary>,
    pub(crate) natural: ScaleSummary,
    pub(crate) relative_standard_error_percent: Option<f64>,
    pub(crate) relative_standard_error_status: String,
}

impl<D: Clone + DescriptorView> UncertaintyRun<D> {
    pub(crate) fn qualified(&self, fit_qualified: bool, metric: MetricOutcome) -> bool {
        qualified(
            fit_qualified,
            metric,
            self.draw_qualification.as_ref(),
            self.d_ofv.as_ref(),
        )
    }

    /// Per-parameter summaries for a chart whose k-th natural parameter is a function of its
    /// k-th coordinate alone in count (a square Jacobian), which every structure but the
    /// eta-only one (held parameters, covariance replication) has.
    pub(crate) fn square_summaries(
        &self,
        draw_request: Option<&UncertaintyDrawRequest>,
    ) -> Vec<SquareSummary<D>> {
        let successful_points = &self.draws.successful_points;
        let fitted_point = &self.fitted_point;
        // An entry owns the next coordinate unless it is held or derived (issue #325), walked in
        // the descriptors' order as the eta-only summaries walk theirs.
        let mut next_coordinate = 0usize;
        let coordinate_of: Vec<Option<usize>> = self
            .parameters
            .iter()
            .map(|descriptor| {
                matches!(
                    descriptor.derivation(),
                    None | Some(ParameterDerivation::Independent)
                )
                .then(|| {
                    next_coordinate += 1;
                    next_coordinate - 1
                })
            })
            .collect();
        self.parameters
            .iter()
            .enumerate()
            .map(|(index, descriptor)| {
                let natural_values = successful_points
                    .iter()
                    .map(|point| point.natural_values[index])
                    .collect::<Vec<_>>();
                let probabilities =
                    draw_request.map_or(&[][..], |draws| draws.quantile_probabilities.as_slice());
                let coordinate = coordinate_of[index].map(|at| {
                    let coordinate_values = successful_points
                        .iter()
                        .map(|point| point.coordinates[at])
                        .collect::<Vec<_>>();
                    scale_summary(
                        &coordinate_values,
                        fitted_point.coordinates[at],
                        self.coordinate_covariance[at][at],
                        probabilities,
                        None,
                        None,
                    )
                });
                let mut natural = scale_summary(
                    &natural_values,
                    fitted_point.natural_values[index],
                    self.natural_covariance[index][index],
                    probabilities,
                    descriptor.lower_bound(),
                    descriptor.upper_bound(),
                );
                // A held parameter's row is all zero, so the delta method would report an exact
                // zero variance for a number nothing estimated: none, as the eta-only report.
                if matches!(
                    descriptor.derivation(),
                    Some(ParameterDerivation::HeldFixed { .. })
                ) {
                    natural.variance = None;
                    natural.standard_deviation = None;
                }
                let relative_standard_error_percent = descriptor
                    .percent_rse_meaningful()
                    .then(|| {
                        natural
                            .standard_deviation
                            .map(|sd| 100.0 * sd / fitted_point.natural_values[index].abs())
                    })
                    .flatten()
                    .filter(|value| value.is_finite());
                SquareSummary {
                    descriptor: descriptor.clone(),
                    coordinate,
                    natural,
                    relative_standard_error_percent,
                    relative_standard_error_status: if relative_standard_error_percent.is_some() {
                        "reported_for_natural_ratio_scale".into()
                    } else {
                        "omitted_for_non_ratio_coupled_or_undefined_quantity".into()
                    },
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d_ofv(below_fitted_objective: usize, unconverged_draws: usize) -> DofvQualification {
        DofvQualification {
            degrees_of_freedom: 2,
            empirical_cdf_direction: String::new(),
            evaluated_draws: 10,
            maximum_chi_square_cdf_excess_over_empirical: Some(0.0),
            one_sided_dkw_allowance: Some(0.1),
            cdf_adequate: true,
            below_fitted_objective,
            unconverged_draws,
        }
    }

    /// A report whose every other condition holds is not qualified while one dOFV was read at a
    /// conditional-mode search that stopped short (issue #283), as it is not while one draw is
    /// below the fitted objective.
    #[test]
    fn a_dofv_read_at_a_stopped_short_search_unqualifies_the_report() {
        let pd = MetricOutcome::PositiveDefinite;
        assert!(qualified(true, pd, None, Some(&d_ofv(0, 0))));
        assert!(!qualified(true, pd, None, Some(&d_ofv(0, 1))));
        assert!(!qualified(true, pd, None, Some(&d_ofv(1, 0))));
        assert!(qualified(true, pd, None, None));
    }

    /// A report whose every other condition holds is not qualified while its covariance was
    /// read from a metric that took a ridge (issue #106): the ridge sets the variance along the
    /// direction the metric did not factor on.
    #[test]
    fn a_covariance_read_from_a_regularized_metric_unqualifies_the_report() {
        for outcome in [
            MetricOutcome::RegularizedIndeterminate,
            MetricOutcome::RegularizedRankDeficient,
            MetricOutcome::RegularizedIndefinite,
            MetricOutcome::RegularizedIllConditioned,
        ] {
            assert!(!qualified(true, outcome, None, Some(&d_ofv(0, 0))));
        }
    }
}
