//! `mantra qsp profile` (issue #329, `docs/qsp.md` "Searching, profiles and local rank"):
//! profiles of the declared objective through the explorer's own grid engine (#65), and the
//! local rank of a named operator at the profile's anchor (#61).
//!
//! The explorer scores the objective the calibration request declares, as a supplied objective
//! named by it: `DeterministicMechanisticLikelihood` is the population negative log likelihood of
//! the compiled pair, evaluated as a fit evaluates it; `WeightedResidualCost` is the cost of
//! `crate::wrc`. A Wilks interval is read only where the objective is on a likelihood scale. The
//! local rank is the classification of the likelihood objective's observed Hessian, or of the
//! cost's `J'WJ`; it is never a structural-identifiability proof.

use crate::compile::{compile, CompilationDigests, Compiled};
use crate::fit::{Estimate, QspFitResult};
use crate::measurements::QspMeasurements;
use crate::protocol::{QspProtocol, Split};
use crate::request::{ObjectiveDeclaration, QspCalibrationRequest, VarianceMeaning};
use crate::wrc::WeightedResidualCost;
use mantra_data::SegmentedPopulation;
use mantra_explore::{
    explore_surface_with, AnchorSpec, EvaluandKind, Exploration, ExplorationReport,
    ExplorationRequest, ExploreOptions, Lineage, SuppliedObjective, SurfaceContext,
};
use mantra_fit::deterministic_calibration::{
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, WEIGHTED_RESIDUAL_COST_NAME,
};
use mantra_identifiability::{analyze_matrix, Combination, SpectrumAssessment, ThresholdSpec};
use mantra_information::InformationKind;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The schema version of a profile result.
pub const QSP_PROFILE_RESULT_SCHEMA: &str = "mantra.qsp-profile-result/v1alpha1";

/// The loading below which a coordinate is left out of a reported combination, as the
/// identifiability report's default.
const LOADING_DISPLAY_THRESHOLD: f64 = 0.05;

/// Where a profile is anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProfileAnchor {
    /// The package's own values.
    Package,
    /// The estimates of a QSP fit of the same inputs.
    Fit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspProfileResult {
    pub schema_version: String,
    /// The declared objective the surface is of.
    pub objective_name: String,
    /// Whether a drop in the objective is a drop in a negative log likelihood, so that a Wilks
    /// interval can be read from it.
    pub likelihood_scale: bool,
    pub anchor: ProfileAnchor,
    pub protocol: String,
    /// The digests of the inputs compiled, the package's own values (never the fit's) included.
    pub digests: CompilationDigests,
    /// The explorer's report of the surface; its points are written beside it.
    #[schemars(with = "serde_json::Value")]
    pub exploration: ExplorationReport,
    /// The local rank of the named operator at the anchor.
    pub local_rank: LocalRank,
}

/// The local rank of a named operator at one point, classified by the identifiability report's
/// own thresholds. It says which directions the objective's curvature leaves flat there, never
/// that a parameter is identifiable or unidentifiable from the model's structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalRank {
    /// The operator classified.
    pub operator: String,
    /// The chart coordinates it is over.
    pub parameters: Vec<String>,
    /// Why it has no classification, where it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<SpectrumAssessment>,
    /// Directions the operator leaves flat, as loadings on the chart coordinates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub null_combinations: Vec<Combination>,
    /// The operator has a materially negative eigenvalue: not a minimum's curvature, or a
    /// numerical failure, so its rank is not read cleanly.
    pub indefinite: bool,
    pub statement: String,
}

/// A profile result and the explorer's run, whose points the caller writes.
pub struct Profile {
    pub result: QspProfileResult,
    pub exploration: Exploration,
}

/// The objective's name, and whether it is on a likelihood scale, under `request`.
fn declared(request: &QspCalibrationRequest) -> (&'static str, bool) {
    match &request.objective {
        ObjectiveDeclaration::DeterministicMechanisticLikelihood => {
            (DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, true)
        }
        ObjectiveDeclaration::WeightedResidualCost {
            variance_meaning, ..
        } => (
            WEIGHTED_RESIDUAL_COST_NAME,
            *variance_meaning == VarianceMeaning::KnownInverseVariance,
        ),
    }
}

/// The package with `fit`'s estimates in place of its values, after checking that `fit` is a
/// fit of these inputs under this objective with a defined total.
pub fn fitted_package(
    package: &ModelPackage,
    compiled: &Compiled,
    request: &QspCalibrationRequest,
    fit: &QspFitResult,
) -> Result<ModelPackage> {
    let (name, _) = declared(request);
    if fit.header.objective_name != name {
        return Err(MantraError::Validation(format!(
            "the fit is under {}, but the calibration request declares {name}",
            fit.header.objective_name
        )));
    }
    if fit.compilation.digests != compiled.report.digests {
        return Err(MantraError::Validation(
            "the fit was compiled from other inputs (its model, protocol, measurement, request \
             or event digests differ from these)"
                .into(),
        ));
    }
    if fit.total.is_none() {
        return Err(MantraError::Validation(
            "the fit has no total: a calibration experiment failed at its point, so it is no \
             anchor"
                .into(),
        ));
    }
    let mut anchored = package.clone();
    for parameter in &mut anchored.scientific_model.parameters {
        let Some(Estimate { value, .. }) = fit
            .estimates
            .iter()
            .find(|estimate| estimate.parameter == parameter.id.0)
        else {
            return Err(MantraError::Validation(format!(
                "the fit reports no estimate of parameter {}",
                parameter.id.0
            )));
        };
        parameter.value = *value;
    }
    Ok(anchored)
}

/// The surface `exploration` declares, of the objective `request` declares, anchored at the
/// package or at `fit`.
#[allow(clippy::too_many_arguments)]
pub fn profile(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    fit: Option<&QspFitResult>,
    exploration: &ExplorationRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<Profile> {
    if policy.capture_subject_failures {
        return Err(MantraError::Validation(
            "a QSP profile scores a point only where every calibration experiment is solved; \
             --capture-failures would score the sum over those that were, so it is refused"
                .into(),
        ));
    }
    let (name, likelihood_scale) = declared(request);
    let mut exploration = exploration.clone();
    let [evaluand] = exploration.evaluands.as_mut_slice() else {
        return Err(MantraError::Validation(
            "a QSP profile scores one evaluand, the declared objective".into(),
        ));
    };
    if evaluand.kind != EvaluandKind::SuppliedObjective {
        return Err(MantraError::Validation(format!(
            "a QSP profile's evaluand is the declared objective, kind supplied_objective; this \
             request's is {:?}",
            evaluand.kind
        )));
    }
    let supplied = SuppliedObjective {
        name: name.into(),
        likelihood_scale,
    };
    match &evaluand.supplied {
        Some(stated) if *stated != supplied => {
            return Err(MantraError::Validation(format!(
                "the evaluand declares {} (likelihood scale {}), but the calibration request's \
                 objective is {name} (likelihood scale {likelihood_scale})",
                stated.name, stated.likelihood_scale
            )))
        }
        _ => evaluand.supplied = Some(supplied),
    }
    let compiled = compile(package, protocol, Some(measurements), Some(request))?;
    let digests = compiled.report.digests.clone();
    let (anchor, anchor_kind, compiled) = match (fit, &exploration.anchor) {
        (None, AnchorSpec::Model) => (ProfileAnchor::Package, "model", compiled),
        (Some(fit), AnchorSpec::FitReport) => {
            let anchored = fitted_package(package, &compiled, request, fit)?;
            (
                ProfileAnchor::Fit,
                "fit_report",
                compile(&anchored, protocol, Some(measurements), Some(request))?,
            )
        }
        (None, AnchorSpec::FitReport) => {
            return Err(MantraError::Validation(
                "the exploration request is anchored at a fit report, and no QSP fit was given"
                    .into(),
            ))
        }
        (Some(_), AnchorSpec::Model) => {
            return Err(MantraError::Validation(
                "a QSP fit was given, but the exploration request is anchored at the model; \
                 anchor it at fit_report"
                    .into(),
            ))
        }
    };
    let calibration = compiled.split(Split::Calibration);
    if calibration.subjects.is_empty() {
        return Err(MantraError::Validation(format!(
            "protocol {} has no calibration experiment with a measurement to profile",
            protocol.id
        )));
    }
    let plan = &compiled.plan;
    let cost = match &request.objective {
        ObjectiveDeclaration::DeterministicMechanisticLikelihood => None,
        ObjectiveDeclaration::WeightedResidualCost { transform, .. } => {
            Some(WeightedResidualCost::new(
                &compiled,
                plan,
                &calibration,
                measurements,
                request,
                *transform,
                policy,
            )?)
        }
    };
    // The likelihood reads the residual parameters, so its surface is over them too and a
    // profile re-optimizes them with the rest, as its fit estimates them; held at the anchor, a
    // profile's rise would overstate the drop and narrow every Wilks interval. The cost never
    // reads them.
    let surface = Surface {
        plan,
        residuals: cost.is_none(),
    };
    let objective = |c: &[f64]| -> std::result::Result<f64, String> {
        match &cost {
            Some(cost) => cost.evaluate(c).map(|at| at.cost),
            None => surface
                .at(c)
                .and_then(|candidate| likelihood_at(&candidate, &calibration, policy)),
        }
        .map_err(|error| error.to_string())
    };
    let natural = |c: &[f64]| -> std::result::Result<Vec<f64>, String> {
        let candidate = surface.at(c).map_err(|error| error.to_string())?;
        Ok(surface.values(&candidate))
    };
    let labels = surface.labels();
    let charts = surface.charts();
    let description = match &cost {
        Some(_) => format!(
            "{name}: {}; the model deterministic given the parameters, the residual \
             parameters not read",
            crate::wrc::WEIGHTED_RESIDUAL_COST_FORMULA
        ),
        None => format!(
            "{name}: {}; evaluated as the {} of the compiled pair",
            crate::fit::DETERMINISTIC_MECHANISTIC_LIKELIHOOD_FORMULA,
            mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
        ),
    };
    let anchor_point = surface.anchor();
    let context = SurfaceContext {
        anchor_kind: anchor_kind.into(),
        coordinate_labels: labels.clone(),
        natural_parameter_names: surface.ids().into_iter().map(|id| id.0).collect(),
        anchor: anchor_point.clone(),
        charts,
        evaluand_description: description,
        gradient_objective: None,
        objective_name: Some(name.into()),
        random_effect_treatment: "none: the model declares no random effect; one subject per \
                                  experiment and replicate"
            .into(),
        objective: &objective,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    let explored = explore_surface_with(
        &exploration,
        &context,
        lineage,
        &ExploreOptions {
            threads: policy.num_threads,
            ..ExploreOptions::default()
        },
    )
    .map_err(MantraError::Validation)?;
    let local_rank = match &cost {
        Some(cost) => local_rank_of_cost(cost, &anchor_point, labels),
        None => local_rank_of_likelihood(plan, &calibration, policy),
    };
    Ok(Profile {
        result: QspProfileResult {
            schema_version: QSP_PROFILE_RESULT_SCHEMA.into(),
            objective_name: name.into(),
            likelihood_scale,
            anchor,
            protocol: protocol.id.clone(),
            digests,
            exploration: explored.report.clone(),
            local_rank,
        },
        exploration: explored,
    })
}

/// The coordinates a profile's surface is over: the fixed effects' chart coordinates, then, for
/// an objective that reads them, the residual parameters' (`residual_log_coordinates`).
struct Surface<'a> {
    plan: &'a ExecutableModelPlan,
    residuals: bool,
}

impl Surface<'_> {
    fn fixed(&self) -> usize {
        self.plan.fixed_parameter_ids.len()
    }

    fn ids(&self) -> Vec<SemanticId> {
        let mut ids = self.plan.fixed_parameter_ids.clone();
        if self.residuals {
            ids.extend(self.plan.residual_parameter_ids());
        }
        ids
    }

    fn anchor(&self) -> Vec<f64> {
        let mut anchor = self.plan.fixed_coordinates();
        if self.residuals {
            anchor.extend(self.plan.residual_log_coordinates());
        }
        anchor
    }

    fn labels(&self) -> Vec<String> {
        let mut labels = self.plan.fixed_coordinate_labels();
        if self.residuals {
            labels.extend(self.plan.residual_coordinate_labels());
        }
        labels
    }

    fn charts(&self) -> Vec<String> {
        let plan = self.plan;
        let mut charts: Vec<String> = plan
            .fixed_parameter_ids
            .iter()
            .map(|id| {
                plan.model
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .map_or("unknown", |p| p.domain.chart_name())
                    .to_string()
            })
            .collect();
        if self.residuals {
            charts.extend(
                plan.residual_parameter_ids()
                    .iter()
                    .map(|id| plan.residual_coordinate_domain(id).chart_name().to_string()),
            );
        }
        charts
    }

    fn at(&self, c: &[f64]) -> Result<ExecutableModelPlan> {
        let (fixed, residual) = c.split_at(self.fixed().min(c.len()));
        let candidate = self.plan.with_free_fixed_coordinates(fixed)?;
        if self.residuals {
            candidate.with_residual_log_coordinates(residual)
        } else {
            Ok(candidate)
        }
    }

    fn values(&self, plan: &ExecutableModelPlan) -> Vec<f64> {
        self.ids()
            .iter()
            .map(|id| {
                plan.model
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .map_or(f64::NAN, |p| p.value)
            })
            .collect()
    }
}

/// The population negative log likelihood of `candidate`, every calibration experiment solved:
/// a failed one fails the point.
fn likelihood_at(
    candidate: &ExecutableModelPlan,
    calibration: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<f64> {
    let evaluation = mantra_engine::evaluate_population(candidate, calibration, policy)?;
    match (evaluation.status, evaluation.objective) {
        (mantra_engine::PopulationStatus::Converged, Some(objective)) => Ok(objective),
        (status, _) => Err(MantraError::Numerical(format!(
            "the population evaluation ended {status:?} with no objective"
        ))),
    }
}

fn classify(
    operator: String,
    parameters: Vec<String>,
    values: Result<Vec<Vec<f64>>>,
    psd_by_construction: bool,
) -> LocalRank {
    let analysis = values.and_then(|values| {
        analyze_matrix(
            &values,
            &parameters,
            None,
            &ThresholdSpec::default(),
            LOADING_DISPLAY_THRESHOLD,
            0.0,
            psd_by_construction,
        )
    });
    let statement = format!(
        "the local rank of the {operator} at the anchor, in its chart coordinates: the \
         directions it leaves flat there, never a structural-identifiability proof or a claim \
         of global uniqueness"
    );
    match analysis {
        Ok(analysis) => LocalRank {
            operator,
            parameters,
            failure: None,
            null_combinations: analysis.null_combinations,
            indefinite: analysis.indefinite,
            spectrum: Some(analysis.spectrum),
            statement,
        },
        Err(error) => LocalRank {
            operator,
            parameters,
            failure: Some(error.to_string()),
            spectrum: None,
            null_combinations: Vec::new(),
            indefinite: false,
            statement,
        },
    }
}

fn local_rank_of_cost(
    cost: &WeightedResidualCost<'_>,
    anchor: &[f64],
    parameters: Vec<String>,
) -> LocalRank {
    classify(
        format!(
            "Gauss-Newton matrix J'WJ of {WEIGHTED_RESIDUAL_COST_NAME} ({})",
            crate::wrc::GAUSS_NEWTON_OPERATOR
        ),
        parameters,
        cost.evaluate(anchor).map(|at| at.gauss_newton),
        true,
    )
}

fn local_rank_of_likelihood(
    plan: &ExecutableModelPlan,
    calibration: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> LocalRank {
    let operator = format!(
        "observed Hessian of {DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME} (the {} of the compiled \
         pair)",
        mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
    );
    let totals = mantra_information::information_totals(
        InformationKind::PopulationLaplaceNllObservedHessian,
        plan,
        calibration,
        policy,
        0.0,
    );
    let (parameters, values) = match totals {
        Ok(totals) if totals.failed_subjects.is_empty() => {
            (totals.information.parameters, Ok(totals.information.values))
        }
        Ok(totals) => (
            plan.fixed_coordinate_labels(),
            Err(MantraError::Numerical(format!(
                "the Hessian failed for subjects {:?}",
                totals.failed_subjects
            ))),
        ),
        Err(error) => (plan.fixed_coordinate_labels(), Err(error)),
    };
    classify(operator, parameters, values, false)
}
