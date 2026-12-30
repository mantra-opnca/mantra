//! Orchestration of the local design screen (issue #61, stage 1): evaluate the named operator at
//! each requested point through the compiled plan, classify its directions, and attribute the
//! resolved subspaces to endpoints, record states, subjects and time windows where the operator
//! decomposes additively.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_information::{
    classify_record_state, information_decomposition,
    laplace_expected_score_information_with_scores, monte_carlo_expected_fim_with_scores,
    InformationDecomposition, InformationKind, InformationMatrix, LaplaceDraws,
    MonteCarloInformationConfig, RecordInformationContribution,
};
use mantra_model::{
    ExecutableModelPlan, ExpectedInformationSupport, MarginalApproximation, RuntimePolicy,
};
use mantra_types::{Diagnostic, MantraError, Result, Status, SubjectId};

use crate::classify::{analyze_matrix, MatrixAnalysis, StochasticInput, StochasticScores};
use crate::linalg::projected_trace;
use crate::probe::run_probe;
use crate::report::*;
use crate::request::{
    AssessmentMode, CensoringTreatment, EvaluationPointSpec, HessianBlock, IdentifiabilityRequest,
    OperatorSpec, TimeWindow,
};
use crate::subspace::principal_angles;
use mantra_explore::ScrambledSobol;

/// Step handed to the information dispatcher; every operator used here is exact so it is ignored.
const UNUSED_STEP: f64 = 1e-6;
/// Closure error above which record contributions are not trusted to add up to the operator.
const CLOSURE_TOLERANCE: f64 = 1e-6;
const SINGLE_ENDPOINT: &str = "(the single declared endpoint)";
const NO_ENDPOINT: &str = "(non-observation record)";
const OUTSIDE_WINDOWS: &str = "(outside declared windows)";

/// The scores behind a Monte Carlo operator, owned (see [`StochasticScores`]).
enum OwnedScores {
    Replicates(Vec<Vec<f64>>),
    Grouped(Vec<Vec<Vec<f64>>>),
}

/// An operator evaluated at one point, before classification.
struct Evaluated {
    information: InformationMatrix,
    replicate_scores: Option<(OwnedScores, f64)>,
    records: Vec<RecordInformationContribution>,
    failed_subjects: Vec<SubjectId>,
    stochastic: Option<StochasticDeclaration>,
}

pub fn assess(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<IdentifiabilityReport> {
    request.validate()?;
    match (request.mode, &lineage.fitted_model_hash) {
        (AssessmentMode::PreFitDesign, Some(_)) => {
            return Err(MantraError::Validation(
                "a fitted point was supplied but the request is mode pre_fit_design; set mode \
                 post_fit so the report records the right provenance"
                    .into(),
            ))
        }
        (AssessmentMode::PostFit, None) => {
            return Err(MantraError::Validation(
                "mode post_fit needs a fitted point (the CLI's --fit-report)".into(),
            ))
        }
        _ => {}
    }
    require_pre_fit_operator(request)?;

    let specs: Vec<EvaluationPointSpec> = if request.evaluation_points.is_empty() {
        vec![EvaluationPointSpec::Anchor]
    } else {
        request.evaluation_points.clone()
    };

    let mut planned: Vec<(String, Result<ExecutableModelPlan>)> = Vec::new();
    for spec in &specs {
        planned.extend(point_plans(plan, spec, request.mode)?);
    }
    let mut points = Vec::with_capacity(planned.len());
    let mut declaration: Option<OperatorDeclaration> = None;
    let mut point_plans_ok: Vec<Option<ExecutableModelPlan>> = Vec::new();
    for (index, (source, point_plan)) in planned.into_iter().enumerate() {
        point_plans_ok.push(point_plan.as_ref().ok().cloned());
        let outcome = assess_point(
            index,
            &source,
            point_plan,
            population,
            request,
            policy,
            &mut declaration,
        );
        points.push(outcome);
    }

    let robustness = robustness_of(&points, request)?;
    let mut report_diagnostics: Vec<Diagnostic> = Vec::new();
    let mut probe_failed = false;
    let ambiguity_probe = match (&request.ambiguity_probe, point_plans_ok.first()) {
        (Some(spec), Some(Some(anchor_plan))) => {
            match run_probe(anchor_plan, population, spec, policy) {
                Ok(probe) => Some(probe),
                Err(error) => {
                    probe_failed = true;
                    report_diagnostics.push(Diagnostic {
                        code: "ambiguity_probe_not_run".into(),
                        status: if matches!(error, MantraError::Unsupported(_)) {
                            Status::Unsupported
                        } else {
                            Status::Failed
                        },
                        message: format!(
                            "the requested alternative-solution probe could not run: {error}"
                        ),
                        context: Default::default(),
                    });
                    None
                }
            }
        }
        (Some(_), _) => {
            probe_failed = true;
            report_diagnostics.push(Diagnostic {
                code: "ambiguity_probe_not_run".into(),
                status: Status::Failed,
                message: "the anchor point is not valid, so the probe has no reference".into(),
                context: Default::default(),
            });
            None
        }
        (None, _) => None,
    };

    let declaration = match declaration {
        Some(declaration) => declaration,
        None => placeholder_declaration(plan, request),
    };
    let denominators = Denominators {
        points_requested: points.len(),
        points_assessed: points
            .iter()
            .filter(|p| p.spectrum.is_some() && p.status != Status::Failed)
            .count(),
        points_failed: points.iter().filter(|p| p.spectrum.is_none()).count(),
        points_indeterminate: points
            .iter()
            .filter(|p| p.state == IdentifiabilityState::Indeterminate)
            .count(),
    };
    let separated = ambiguity_probe.as_ref().is_some_and(|probe| {
        probe
            .candidates
            .iter()
            .any(|c| c.kind == CandidateKind::SeparatedAlternative)
    });
    let mut state = overall_state(&points, robustness.as_ref(), separated, probe_failed);
    // Issue #216: a trajectory whose structural and covariance pathways are not identifiable apart
    // is a null of the design, whatever the operator's own spectrum says; the same check a fit of
    // the model runs before it starts.
    let pathway_overlap = point_plans_ok
        .first()
        .and_then(|plan| plan.as_ref())
        .and_then(|anchor| {
            mantra_information::pathway_overlap(
                anchor,
                population,
                &mantra_fit::PATHWAY_OVERLAP_DRAWS,
                "the anchor point",
                policy,
            )
        });
    if let Some(check) = &pathway_overlap {
        let nulls: Vec<&str> = check.nulls().map(|t| t.covariate.0.as_str()).collect();
        if !nulls.is_empty() {
            state = IdentifiabilityState::LocallyUnidentifiableUnderDesign;
            report_diagnostics.push(Diagnostic {
                code: "trajectory_pathways_not_separable".into(),
                status: Status::NotIdentifiable,
                message: format!(
                    "the structural and covariance pathways of the FREM trajectory of {} are a \
                     null of the design (relative eigenvalue below {:.0e}): a fit of this model \
                     is refused",
                    nulls.join(", "),
                    check.null_below
                ),
                context: Default::default(),
            });
        }
    }
    let status = match state {
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints => Status::Ok,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign => Status::NotIdentifiable,
        IdentifiabilityState::CandidateGlobalAmbiguity => Status::NotIdentifiable,
        IdentifiabilityState::WeaklyInformedUnderDesign => Status::Warning,
        IdentifiabilityState::Indeterminate => {
            if points.iter().all(|p| p.status == Status::Unsupported) {
                Status::Unsupported
            } else if points.iter().all(|p| p.spectrum.is_none()) {
                Status::Failed
            } else {
                Status::Warning
            }
        }
    };
    let random_effect_flags = points
        .iter()
        .find(|p| p.spectrum.is_some())
        .and_then(|anchor| {
            point_plans_ok
                .first()
                .and_then(|plan| plan.as_ref())
                .map(|plan| random_effect_flags(plan, anchor, &declaration, request))
        })
        .unwrap_or_default();
    let limitations = limitations(&declaration, request, &points, ambiguity_probe.as_ref());
    Ok(IdentifiabilityReport {
        schema_version: IDENTIFIABILITY_REPORT_SCHEMA.into(),
        mode: request.mode,
        state,
        status,
        lineage,
        operator: declaration,
        thresholds: request.thresholds,
        denominators,
        points,
        robustness,
        post_fit: None,
        random_effect_flags,
        ambiguity_probe,
        pathway_overlap,
        diagnostics: report_diagnostics,
        limitations,
    })
}

/// One point's assessment of the request's operator at `plan`, with no report around it (used by
/// the post-fit comparison of the expected design at the start and fitted points).
pub(crate) fn assess_expected_design(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    policy: &RuntimePolicy,
) -> PointAssessment {
    let mut declaration = None;
    assess_point(
        0,
        "expected_design",
        Ok(plan.clone()),
        population,
        request,
        policy,
        &mut declaration,
    )
}

fn require_pre_fit_operator(request: &IdentifiabilityRequest) -> Result<()> {
    if request.mode == AssessmentMode::PreFitDesign
        && matches!(
            request.operator,
            OperatorSpec::LaplaceObservedHessian { .. }
                | OperatorSpec::AdaptiveGaussHermiteObservedHessian { .. }
                | OperatorSpec::ConditionalGaussNewton
                | OperatorSpec::ScoreOuterProduct
        )
    {
        return Err(MantraError::Validation(
            "laplace_observed_hessian, adaptive_gauss_hermite_observed_hessian, \
             conditional_gauss_newton and score_outer_product are realized-data operators; they \
             belong to mode post_fit"
                .into(),
        ));
    }
    Ok(())
}

fn point_plans(
    plan: &ExecutableModelPlan,
    spec: &EvaluationPointSpec,
    mode: AssessmentMode,
) -> Result<Vec<(String, Result<ExecutableModelPlan>)>> {
    match spec {
        EvaluationPointSpec::Anchor => {
            let source = match mode {
                AssessmentMode::PreFitDesign => "package_values",
                AssessmentMode::PostFit => "fitted_values",
            };
            Ok(vec![(source.into(), Ok(plan.clone()))])
        }
        EvaluationPointSpec::Explicit {
            label, coordinates, ..
        } => {
            let labels = plan.free_fixed_coordinate_labels();
            let mut values = plan.free_fixed_coordinates();
            for item in coordinates {
                let position = labels
                    .iter()
                    .position(|candidate| *candidate == item.coordinate)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "evaluation point {label}: unknown chart coordinate {} (the model's \
                             coordinates are {})",
                            item.coordinate,
                            labels.join(", ")
                        ))
                    })?;
                values[position] = item.value;
            }
            Ok(vec![(
                format!("explicit:{label}"),
                plan.with_free_fixed_coordinates(&values),
            )])
        }
        EvaluationPointSpec::SobolEnsemble(ensemble) => {
            let anchor = plan.free_fixed_coordinates();
            let sobol = ScrambledSobol::new(anchor.len(), ensemble.seed, 0, true)
                .map_err(MantraError::Validation)?;
            Ok((0..ensemble.count)
                .map(|k| {
                    let u = sobol.point(k as u64);
                    let values: Vec<f64> = anchor
                        .iter()
                        .zip(&u)
                        .map(|(c, u)| c + ensemble.chart_radius * (2.0 * u - 1.0))
                        .collect();
                    (
                        format!("ensemble:{}:{k}", ensemble.seed),
                        plan.with_free_fixed_coordinates(&values),
                    )
                })
                .collect())
        }
    }
}

fn assess_point(
    index: usize,
    source: &str,
    point_plan: Result<ExecutableModelPlan>,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    policy: &RuntimePolicy,
    declaration: &mut Option<OperatorDeclaration>,
) -> PointAssessment {
    let empty = |status: Status, error: String| PointAssessment {
        index,
        source: source.into(),
        coordinate_labels: Vec::new(),
        coordinates: Vec::new(),
        natural_values: Vec::new(),
        status,
        state: IdentifiabilityState::Indeterminate,
        error: Some(error),
        spectrum: None,
        subspaces: Vec::new(),
        membership: Vec::new(),
        null_combinations: Vec::new(),
        estimable_combinations: Vec::new(),
        record_counts: BTreeMap::new(),
        contributions: Vec::new(),
        contributions_unavailable: None,
        decomposition_closure_error: None,
        diagnostics: Vec::new(),
    };
    let plan = match point_plan {
        Ok(plan) => plan,
        Err(error) => {
            return empty(
                Status::Failed,
                format!("evaluation point is not valid: {error}"),
            )
        }
    };
    let mut point = empty(Status::Failed, String::new());
    point.error = None;
    point.coordinate_labels = plan.free_fixed_coordinate_labels();
    point.coordinates = plan.free_fixed_coordinates();
    point.natural_values = plan
        .fixed_parameter_values()
        .into_iter()
        .map(|(name, value)| NamedValue { name, value })
        .collect();
    point.record_counts = record_counts(population);

    let evaluated = match evaluate_operator(
        &request.operator,
        request.marginal_approximation,
        &plan,
        population,
        policy,
    ) {
        Ok(evaluated) => evaluated,
        Err(error) => {
            let unsupported = matches!(error, MantraError::Unsupported(_));
            point.status = if unsupported {
                Status::Unsupported
            } else {
                Status::Failed
            };
            point.error = Some(error.to_string());
            point.diagnostics.push(Diagnostic {
                code: if unsupported {
                    "operator_unsupported_for_design".into()
                } else {
                    "operator_evaluation_failed".into()
                },
                status: point.status,
                message: error.to_string(),
                context: Default::default(),
            });
            return point;
        }
    };

    let endpoint_support = endpoint_support(&plan);
    if declaration.is_none() {
        *declaration = Some(OperatorDeclaration {
            kind: evaluated.information.kind,
            parameters: evaluated.information.parameters.clone(),
            chart: evaluated.information.chart.clone(),
            expectation: evaluated.information.expectation.clone(),
            random_effect_treatment: evaluated.information.random_effect_treatment.clone(),
            observation_model: evaluated.information.observation_model.clone(),
            censoring_treatment: evaluated.information.censoring_treatment.clone(),
            missing_treatment: evaluated.information.missing_treatment.clone(),
            regularization: evaluated.information.regularization,
            factorization_status: evaluated.information.factorization_status.clone(),
            endpoint_support: endpoint_support.clone(),
            stochastic: evaluated.stochastic.clone(),
            positive_semidefinite_by_construction: psd_by_construction(evaluated.information.kind),
        });
    }

    // Everything that makes the screen incomplete is collected here; any one of them caps the
    // point at `indeterminate`, because a stronger claim would rest on a silent coercion.
    let mut incomplete: Vec<String> = Vec::new();
    if !evaluated.failed_subjects.is_empty() {
        incomplete.push(format!(
            "{} subject(s) failed evaluation and contribute nothing: {}",
            evaluated.failed_subjects.len(),
            evaluated
                .failed_subjects
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let closed_form = !matches!(
        request.operator,
        OperatorSpec::MonteCarloExpectedFim { .. }
            | OperatorSpec::LaplaceExpectedScoreInformation { .. }
    );
    if closed_form {
        for support in &endpoint_support {
            if support.expected_information_support == "unit_weight_default" {
                incomplete.push(format!(
                    "endpoint {} has no declared Fisher weight (a legacy unit weight would be \
                     assumed silently); declare `fisher_weight` or use monte_carlo_expected_fim",
                    support.endpoint
                ));
            }
        }
        let mut censored = point.record_counts.get("censored").copied().unwrap_or(0);
        if matches!(request.operator, OperatorSpec::EventTimeExpectedInformation) {
            // An event time's censoring is in its expectation, never an exact observation.
            censored -= event_time_censorings(&plan, population);
        }
        if censored > 0 {
            match request.censoring {
                CensoringTreatment::Reject => incomplete.push(format!(
                    "{censored} censored record(s): this operator scores a censored record as an \
                     exact observation; set censoring to \
                     treat_as_observed_design_approximation to accept that approximation"
                )),
                CensoringTreatment::TreatAsObservedDesignApproximation => {
                    point.diagnostics.push(Diagnostic {
                        code: "censoring_treated_as_observed".into(),
                        status: Status::Warning,
                        message: format!(
                            "{censored} censored record(s) contribute their observed-record \
                             information (the operator's stated design approximation)"
                        ),
                        context: Default::default(),
                    })
                }
            }
        }
    }
    if let OperatorSpec::LaplaceExpectedScoreInformation { .. } = &request.operator {
        let dimension = evaluated.information.parameters.len();
        let samples = evaluated.stochastic.as_ref().map_or(0, |s| s.samples);
        if samples < dimension {
            incomplete.push(format!(
                "{samples} virtual subject(s) cannot resolve {dimension} coordinates: the score \
                 outer product has rank at most the number of virtual subjects"
            ));
        }
    }
    if let OperatorSpec::MonteCarloExpectedFim { samples, .. } = &request.operator {
        let dimension = evaluated.information.parameters.len();
        if *samples < dimension {
            incomplete.push(format!(
                "{samples} Monte Carlo sample(s) cannot resolve {dimension} coordinates: the \
                 score outer product has rank at most the sample count"
            ));
        }
    }

    let analysis = match analyze_matrix(
        &evaluated.information.values,
        &evaluated.information.parameters,
        evaluated
            .replicate_scores
            .as_ref()
            .map(|(scores, half_width_se)| StochasticInput {
                scores: match scores {
                    OwnedScores::Replicates(scores) => StochasticScores::Replicates(scores),
                    OwnedScores::Grouped(groups) => StochasticScores::Grouped(groups),
                },
                half_width_se: *half_width_se,
            }),
        &request.thresholds,
        request.loading_display_threshold,
        evaluated.information.regularization,
        psd_by_construction(evaluated.information.kind),
    ) {
        Ok(analysis) => analysis,
        Err(error) => {
            point.error = Some(error.to_string());
            point.diagnostics.push(Diagnostic {
                code: "operator_not_classifiable".into(),
                status: Status::Failed,
                message: error.to_string(),
                context: Default::default(),
            });
            return point;
        }
    };

    attribute_contributions(&mut point, &analysis, &evaluated, request, &mut incomplete);
    point.diagnostics.extend(analysis.diagnostics.clone());
    for reason in &incomplete {
        point.diagnostics.push(Diagnostic {
            code: "screen_incomplete".into(),
            status: Status::Warning,
            message: reason.clone(),
            context: Default::default(),
        });
    }
    point.state = if !incomplete.is_empty() || analysis.indefinite {
        IdentifiabilityState::Indeterminate
    } else if analysis.spectrum.null_dimension > 0 {
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    } else if analysis.spectrum.indeterminate_dimension > 0 {
        IdentifiabilityState::Indeterminate
    } else if analysis.spectrum.weak_dimension > 0 {
        IdentifiabilityState::WeaklyInformedUnderDesign
    } else {
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    };
    point.status = match point.state {
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints => Status::Ok,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign => Status::NotIdentifiable,
        _ => Status::Warning,
    };
    point.spectrum = Some(analysis.spectrum);
    point.subspaces = analysis.subspaces;
    point.membership = analysis.membership;
    point.null_combinations = analysis.null_combinations;
    point.estimable_combinations = analysis.estimable_combinations;
    point
}

fn psd_by_construction(kind: InformationKind) -> bool {
    !matches!(
        kind,
        InformationKind::PopulationObservedHessian
            | InformationKind::PopulationConditionalNllObservedHessian
            | InformationKind::PopulationLaplaceNllObservedHessian
            | InformationKind::PopulationAgqNllObservedHessian { .. }
            | InformationKind::PopulationMixtureAgqNllObservedHessian { .. }
            | InformationKind::PopulationMixtureLaplaceNllObservedHessian
    )
}

fn evaluate_operator(
    operator: &OperatorSpec,
    approximation: MarginalApproximation,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Evaluated> {
    let from_decomposition = |decomposition: InformationDecomposition| Evaluated {
        information: decomposition.information,
        replicate_scores: None,
        records: decomposition.records,
        failed_subjects: decomposition.failed_subjects,
        stochastic: None,
    };
    let dispatch = |kind: InformationKind| {
        information_decomposition(kind, plan, population, policy, UNUSED_STEP)
            .map(from_decomposition)
    };
    match operator {
        OperatorSpec::EtaZeroExpectedFim => {
            dispatch(InformationKind::IndividualExpectedFimAtEtaZero)
        }
        OperatorSpec::EventTimeExpectedInformation => {
            dispatch(InformationKind::EventTimeExpectedInformationAtEtaZero)
        }
        OperatorSpec::LatentZeroExpectedFim => {
            dispatch(InformationKind::FixedEffectExpectedFimAtLatentZero)
        }
        OperatorSpec::OmegaExpectedInformation => {
            dispatch(InformationKind::OmegaExpectedInformationLogCholesky)
        }
        OperatorSpec::ResidualExpectedInformation => {
            dispatch(InformationKind::ResidualExpectedInformationLogPositive)
        }
        OperatorSpec::MonteCarloExpectedFim {
            samples,
            seed,
            interval_half_width_se,
        } => {
            let (result, scores) = monte_carlo_expected_fim_with_scores(
                plan,
                population,
                policy,
                &MonteCarloInformationConfig {
                    samples: *samples,
                    seed: *seed,
                },
            )?;
            Ok(Evaluated {
                information: result.information,
                replicate_scores: Some((OwnedScores::Replicates(scores), *interval_half_width_se)),
                records: Vec::new(),
                failed_subjects: Vec::new(),
                stochastic: Some(StochasticDeclaration {
                    samples: result.samples,
                    seed: result.seed,
                    uncertainty_rule: format!(
                        "per-direction half-width = {interval_half_width_se} x the first-order \
                         delta-method standard error of the eigenvalue, sd_s[(v . score_s)^2] / \
                         sqrt(S) over the {} replicate scores (eigenvector estimation error is \
                         second order and ignored); a class is assigned only when the whole \
                         interval lies on one side of every cutoff, otherwise indeterminate",
                        result.samples
                    ),
                }),
            })
        }
        OperatorSpec::LaplaceExpectedScoreInformation {
            virtual_subjects,
            seed,
            interval_half_width_se,
            conditional_hessian_flag_below,
        } => laplace_expected_score_operator(
            plan,
            population,
            policy,
            &LaplaceDraws {
                virtual_subjects: *virtual_subjects,
                seed: *seed,
                run_id: None,
            },
            *interval_half_width_se,
            *conditional_hessian_flag_below,
        ),
        OperatorSpec::ConditionalGaussNewton => dispatch(InformationKind::ConditionalGaussNewton),
        OperatorSpec::ScoreOuterProduct => dispatch(InformationKind::SubjectScoreOuterProduct),
        OperatorSpec::LaplaceObservedHessian { block } => restrict_hessian_block(
            dispatch(InformationKind::PopulationLaplaceNllObservedHessian)?,
            *block,
            plan,
        ),
        OperatorSpec::AdaptiveGaussHermiteObservedHessian { block } => {
            let spec = approximation
                .kind()
                .adaptive_grid()
                .and_then(|spec| {
                    std::num::NonZeroUsize::new(spec.nodes_per_dimension)
                        .map(|nodes| (nodes, spec.grid_factor, spec.anchor))
                })
                .ok_or_else(|| {
                    MantraError::Validation(
                        "adaptive_gauss_hermite_observed_hessian needs a multi-node \
                         marginal_approximation"
                            .into(),
                    )
                })?;
            restrict_hessian_block(
                dispatch(InformationKind::PopulationAgqNllObservedHessian {
                    nodes_per_dimension: spec.0,
                    grid_factor: spec.1,
                    anchor: spec.2,
                })?,
                *block,
                plan,
            )
        }
    }
}

/// The Laplace expected score information over every coordinate, scaled to unit diagonal (issue
/// #216). Each template subject's draws are a group: the total is the sum of the groups' mean
/// outer products, and a direction's error is grouped the same way. A failed virtual subject is
/// named, and its template subject's group is left out of the matrix, which makes the point
/// indeterminate.
fn laplace_expected_score_operator(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    draws: &LaplaceDraws,
    interval_half_width_se: f64,
    conditional_hessian_flag_below: f64,
) -> Result<Evaluated> {
    let (result, groups) = laplace_expected_score_information_with_scores(
        plan,
        population,
        draws,
        conditional_hessian_flag_below,
        policy,
    )?;
    if groups.is_empty() {
        return Err(MantraError::Numerical(format!(
            "every template subject had a failed virtual subject ({} failure(s)), so the Laplace \
             expected score information has no group to average",
            result.failures.len()
        )));
    }
    let d = result.parameters.len();
    let mut raw = vec![vec![0.0; d]; d];
    for group in &groups {
        let r = group.len() as f64;
        for score in group {
            for a in 0..d {
                for b in 0..d {
                    raw[a][b] += score[a] * score[b] / r;
                }
            }
        }
    }
    // Unit diagonal: each coordinate in its own information's units, so the eigenvalues compare
    // across coordinates written in any units. A coordinate with no information stays a zero row.
    let scale: Vec<f64> = (0..d)
        .map(|i| {
            if raw[i][i] > 0.0 && raw[i][i].is_finite() {
                1.0 / raw[i][i].sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let values: Vec<Vec<f64>> = (0..d)
        .map(|a| (0..d).map(|b| scale[a] * raw[a][b] * scale[b]).collect())
        .collect();
    let groups: Vec<Vec<Vec<f64>>> = groups
        .into_iter()
        .map(|group| {
            group
                .into_iter()
                .map(|score| score.iter().zip(&scale).map(|(s, c)| s * c).collect())
                .collect()
        })
        .collect();
    let uninformed: Vec<String> = (0..d)
        .filter(|&i| scale[i] == 0.0)
        .map(|i| result.parameters[i].clone())
        .collect();
    let failed_subjects = result
        .failures
        .iter()
        .map(|failure| {
            SubjectId(format!(
                "{}#v{} ({})",
                failure.subject.0, failure.draw, failure.status
            ))
        })
        .collect();
    let samples = groups.iter().map(Vec::len).sum::<usize>();
    Ok(Evaluated {
        information: InformationMatrix {
            kind: InformationKind::LaplaceExpectedScoreInformation,
            parameters: result.parameters,
            chart: "theta = [fixed effects on their charts; residual parameters on the log; Omega \
                    log-Cholesky], scaled to unit diagonal"
                .into(),
            expectation: format!(
                "{}; scaled to unit diagonal (D^-1/2 I D^-1/2, D its diagonal), so each \
                 eigenvalue is an efficiency of its direction{}",
                result.expectation,
                if uninformed.is_empty() {
                    String::new()
                } else {
                    format!(
                        "; coordinate(s) with no information at all are zero rows: {}",
                        uninformed.join(", ")
                    )
                }
            ),
            random_effect_treatment: result.random_effect_treatment,
            observation_model: "each endpoint's declared likelihood, simulated and scored".into(),
            censoring_treatment: "censored records simulated and scored by their censored \
                                  likelihood"
                .into(),
            missing_treatment: "missing and excluded records are not simulated and contribute \
                                nothing"
                .into(),
            regularization: 0.0,
            factorization_status: "not factored (an outer-product average)".into(),
            values,
        },
        replicate_scores: Some((OwnedScores::Grouped(groups), interval_half_width_se)),
        records: Vec::new(),
        failed_subjects,
        stochastic: Some(StochasticDeclaration {
            samples,
            seed: draws.seed,
            uncertainty_rule: format!(
                "per-direction half-width = {interval_half_width_se} x the first-order \
                 delta-method standard error of the eigenvalue, sqrt(sum_s var_r[(v . score_sr)^2] \
                 / R) over each template subject's {} virtual subjects (each subject's own Monte \
                 Carlo error; their differences are not noise); a class is assigned only when the \
                 whole interval lies on one side of every cutoff, otherwise indeterminate",
                draws.virtual_subjects
            ),
        }),
    })
}

/// `FixedEffectBlock` keeps the principal submatrix on the free fixed effects; `FullTheta` is the
/// operator as evaluated. The caveat is appended to the operator's own expectation statement.
fn restrict_hessian_block(
    mut evaluated: Evaluated,
    block: HessianBlock,
    plan: &ExecutableModelPlan,
) -> Result<Evaluated> {
    if block == HessianBlock::FixedEffectBlock {
        let p = plan.free_fixed_parameter_ids().len();
        let info = &mut evaluated.information;
        if info.parameters.len() < p {
            return Err(MantraError::Numerical(
                "the observed Hessian has fewer coordinates than free fixed effects".into(),
            ));
        }
        info.parameters.truncate(p);
        info.values = info
            .values
            .iter()
            .take(p)
            .map(|row| row[..p].to_vec())
            .collect();
        info.expectation.push_str(
            "; restricted to the fixed-effect principal block, which treats the \
             residual and covariance coordinates as known (it is not the marginal \
             Schur-complement information)",
        );
    }
    Ok(evaluated)
}

fn endpoint_support(plan: &ExecutableModelPlan) -> Vec<EndpointSupport> {
    plan.endpoints
        .iter()
        .map(|endpoint| EndpointSupport {
            endpoint: endpoint.id.0.clone(),
            expected_information_support: match endpoint.residual.expected_information_support() {
                ExpectedInformationSupport::ClosedForm => "closed_form".into(),
                ExpectedInformationSupport::UnitWeightDefault => "unit_weight_default".into(),
                ExpectedInformationSupport::Enumerated => "enumerated".into(),
                ExpectedInformationSupport::MonteCarloScore => "monte_carlo_score".into(),
                ExpectedInformationSupport::ExactSubjectLaw => "exact_subject_law".into(),
                ExpectedInformationSupport::Unsupported(reason) => {
                    format!("unsupported: {reason}")
                }
            },
        })
        .collect()
}

fn record_counts(population: &SegmentedPopulation) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for subject in &population.subjects {
        for record in &subject.events {
            *counts
                .entry(classify_record_state(&record.event).0.to_string())
                .or_insert(0) += 1;
        }
    }
    counts
}

/// The records [`record_counts`] counts as censored that belong to a `time_to_event` endpoint.
fn event_time_censorings(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> usize {
    population
        .subjects
        .iter()
        .flat_map(|subject| &subject.events)
        .filter(|record| {
            classify_record_state(&record.event).0 == "censored"
                && plan
                    .endpoint_index(record.endpoint.as_ref())
                    .is_ok_and(|index| plan.endpoints[index].time_to_event.is_some())
        })
        .count()
}

fn additive_records(kind: InformationKind) -> bool {
    matches!(
        kind,
        InformationKind::IndividualExpectedFimAtEtaZero
            | InformationKind::EventTimeExpectedInformationAtEtaZero
            | InformationKind::FixedEffectExpectedFimAtLatentZero
            | InformationKind::ConditionalGaussNewton
            | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
    )
}

fn attribute_contributions(
    point: &mut PointAssessment,
    analysis: &MatrixAnalysis,
    evaluated: &Evaluated,
    request: &IdentifiabilityRequest,
    incomplete: &mut Vec<String>,
) {
    let kind = evaluated.information.kind;
    if !additive_records(kind) {
        point.contributions_unavailable = Some(format!(
            "{} has no additive per-record decomposition (it is {}); only the operator-level \
             subspaces are reported",
            serde_name(kind),
            if evaluated.replicate_scores.is_some() {
                "a Monte Carlo score outer product, an average of squares rather than a sum over records"
            } else {
                "not a sum of independent record contributions"
            }
        ));
        return;
    }
    if evaluated.records.is_empty() {
        point.contributions_unavailable =
            Some("the operator returned no record contributions".into());
        return;
    }
    let n = evaluated.information.parameters.len();
    let mut summed = vec![vec![0.0; n]; n];
    for record in &evaluated.records {
        for (i, row) in record.values.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                summed[i][j] += value;
            }
        }
    }
    let scale = evaluated
        .information
        .values
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let closure = evaluated
        .information
        .values
        .iter()
        .zip(&summed)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max)
        / scale;
    point.decomposition_closure_error = Some(closure);
    if closure > CLOSURE_TOLERANCE {
        point.contributions_unavailable = Some(format!(
            "record contributions sum to the operator only to relative error {closure:.3e}; \
             attribution is withheld rather than reported from a partial decomposition"
        ));
        incomplete.push(format!(
            "record contributions do not sum to the operator (relative error {closure:.3e})"
        ));
        return;
    }
    for class in [
        DirectionClass::Null,
        DirectionClass::Weak,
        DirectionClass::Informed,
    ] {
        let basis: Vec<&Vec<f64>> = analysis
            .classes
            .iter()
            .zip(&analysis.eigensystem.vectors)
            .filter(|(c, _)| **c == class)
            .map(|(_, v)| v)
            .collect();
        if basis.is_empty() {
            continue;
        }
        point.contributions.push(rollup(
            &evaluated.records,
            &evaluated.information.values,
            class,
            &basis,
            &request.time_windows,
        ));
    }
}

/// Information that `records` carry on the subspace spanned by the orthonormal `basis`
/// (`trace(P M)` per key), against the whole matrix `total` the records are meant to sum to.
pub(crate) fn rollup(
    records: &[RecordInformationContribution],
    total_matrix: &[Vec<f64>],
    class: DirectionClass,
    basis: &[&Vec<f64>],
    windows: &[TimeWindow],
) -> SubspaceContributions {
    let n = total_matrix.len();
    let trace_total: f64 = (0..n).map(|i| total_matrix[i][i]).sum();
    let total = projected_trace(total_matrix, basis);
    let share = |value: f64| -> Option<f64> {
        (total > (1e-12 * trace_total).max(f64::MIN_POSITIVE)).then_some(value / total)
    };
    let mut by_endpoint: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut by_state: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut by_subject: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut by_window: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for record in records {
        let projected = projected_trace(&record.values, basis);
        let add = |map: &mut BTreeMap<String, (f64, usize)>, key: String| {
            let entry = map.entry(key).or_insert((0.0, 0));
            entry.0 += projected;
            entry.1 += 1;
        };
        add(
            &mut by_endpoint,
            record.endpoint.clone().unwrap_or_else(|| {
                if is_observation_state(&record.record_state) {
                    SINGLE_ENDPOINT.into()
                } else {
                    NO_ENDPOINT.into()
                }
            }),
        );
        add(&mut by_state, record.record_state.clone());
        add(&mut by_subject, record.subject.0.clone());
        if !windows.is_empty() {
            add(&mut by_window, window_label(windows, record.time));
        }
    }
    let rows = |map: BTreeMap<String, (f64, usize)>| -> Vec<ContributionRow> {
        map.into_iter()
            .map(|(key, (projected, records))| ContributionRow {
                key,
                projected_information: projected,
                fraction: share(projected),
                records,
            })
            .collect()
    };
    SubspaceContributions {
        class,
        dimension: basis.len(),
        total_projected_information: total,
        by_endpoint: rows(by_endpoint),
        by_record_state: rows(by_state),
        by_subject: rows(by_subject),
        by_time_window: rows(by_window),
    }
}

fn is_observation_state(state: &str) -> bool {
    matches!(
        state,
        "observed" | "censored" | "aggregate" | "missing" | "excluded"
    )
}

fn window_label(windows: &[TimeWindow], time: f64) -> String {
    windows
        .iter()
        .find(|w| time >= w.start && time < w.end)
        .map_or_else(|| OUTSIDE_WINDOWS.to_string(), |w| w.label.clone())
}

fn serde_name(kind: InformationKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{kind:?}"))
}

fn overall_state(
    points: &[PointAssessment],
    robustness: Option<&RobustnessAssessment>,
    separated_alternative: bool,
    probe_failed: bool,
) -> IdentifiabilityState {
    use IdentifiabilityState::*;
    let assessed: Vec<&PointAssessment> = points.iter().filter(|p| p.spectrum.is_some()).collect();
    let null_everywhere = !assessed.is_empty()
        && assessed
            .iter()
            .all(|p| p.state == LocallyUnidentifiableUnderDesign);
    let null_somewhere = assessed
        .iter()
        .any(|p| p.state == LocallyUnidentifiableUnderDesign);
    if null_everywhere {
        // A resolved null subspace at every tested point is a finding no other point can undo.
        LocallyUnidentifiableUnderDesign
    } else if points.len() == 1 && null_somewhere {
        LocallyUnidentifiableUnderDesign
    } else if points.iter().any(|p| p.state == Indeterminate) || probe_failed {
        Indeterminate
    } else if null_somewhere
        || points.iter().any(|p| p.state == WeaklyInformedUnderDesign)
        || robustness.is_some_and(|r| {
            r.subspaces
                .iter()
                .any(|s| matches!(s.verdict, RobustnessVerdict::Unstable))
        })
    {
        // Null at some points only, or a class that rotates between points: unstable over the
        // declared audit, which is weak evidence by definition, not a resolved null.
        if separated_alternative {
            CandidateGlobalAmbiguity
        } else {
            WeaklyInformedUnderDesign
        }
    } else if separated_alternative {
        CandidateGlobalAmbiguity
    } else {
        LocallyIdentifiedAtTestedPoints
    }
}

fn robustness_of(
    points: &[PointAssessment],
    request: &IdentifiabilityRequest,
) -> Result<Option<RobustnessAssessment>> {
    let assessed: Vec<&PointAssessment> = points.iter().filter(|p| p.spectrum.is_some()).collect();
    if assessed.len() < 2 {
        return Ok(None);
    }
    let tolerance = request.robustness.angle_tolerance;
    let basis_of = |point: &PointAssessment, class: DirectionClass| -> Vec<Vec<f64>> {
        point
            .subspaces
            .iter()
            .find(|s| s.class == class)
            .map(|s| s.basis.clone())
            .unwrap_or_default()
    };
    let mut subspaces = Vec::new();
    for class in [DirectionClass::Null, DirectionClass::Weak] {
        let anchor_basis = basis_of(assessed[0], class);
        let mut dimensions = Vec::new();
        let mut angles = Vec::new();
        for point in &assessed {
            let basis = basis_of(point, class);
            dimensions.push(basis.len());
            if anchor_basis.is_empty() || basis.is_empty() {
                angles.push(None);
            } else {
                let all = principal_angles(&anchor_basis, &basis)?;
                angles.push(all.iter().copied().fold(None, |acc: Option<f64>, a| {
                    Some(acc.map_or(a, |m| m.max(a)))
                }));
            }
        }
        let present = dimensions.iter().filter(|d| **d > 0).count();
        let verdict = if present == 0 {
            RobustnessVerdict::Absent
        } else if present < dimensions.len() {
            RobustnessVerdict::PointSpecific
        } else if dimensions.iter().all(|d| *d == dimensions[0])
            && angles.iter().flatten().all(|a| *a <= tolerance)
        {
            RobustnessVerdict::Persistent
        } else {
            RobustnessVerdict::Unstable
        };
        subspaces.push(SubspaceRobustness {
            class,
            verdict,
            dimension_by_point: dimensions,
            max_principal_angle_by_point: angles,
            angle_tolerance: tolerance,
        });
    }
    Ok(Some(RobustnessAssessment {
        points_compared: assessed.len(),
        subspaces,
    }))
}

fn placeholder_declaration(
    plan: &ExecutableModelPlan,
    request: &IdentifiabilityRequest,
) -> OperatorDeclaration {
    let kind = match &request.operator {
        OperatorSpec::EtaZeroExpectedFim => InformationKind::IndividualExpectedFimAtEtaZero,
        OperatorSpec::EventTimeExpectedInformation => {
            InformationKind::EventTimeExpectedInformationAtEtaZero
        }
        OperatorSpec::LatentZeroExpectedFim => InformationKind::FixedEffectExpectedFimAtLatentZero,
        OperatorSpec::MonteCarloExpectedFim { .. } => InformationKind::MonteCarloExpectedFim,
        OperatorSpec::LaplaceExpectedScoreInformation { .. } => {
            InformationKind::LaplaceExpectedScoreInformation
        }
        OperatorSpec::OmegaExpectedInformation => {
            InformationKind::OmegaExpectedInformationLogCholesky
        }
        OperatorSpec::ResidualExpectedInformation => {
            InformationKind::ResidualExpectedInformationLogPositive
        }
        OperatorSpec::LaplaceObservedHessian { .. } => {
            InformationKind::PopulationLaplaceNllObservedHessian
        }
        OperatorSpec::AdaptiveGaussHermiteObservedHessian { .. } => request
            .marginal_approximation
            .kind()
            .adaptive_grid()
            .and_then(|spec| {
                std::num::NonZeroUsize::new(spec.nodes_per_dimension).map(|nodes_per_dimension| {
                    InformationKind::PopulationAgqNllObservedHessian {
                        nodes_per_dimension,
                        grid_factor: spec.grid_factor,
                        anchor: spec.anchor,
                    }
                })
            })
            .unwrap_or(InformationKind::PopulationLaplaceNllObservedHessian),
        OperatorSpec::ConditionalGaussNewton => InformationKind::ConditionalGaussNewton,
        OperatorSpec::ScoreOuterProduct => InformationKind::SubjectScoreOuterProduct,
    };
    OperatorDeclaration {
        kind,
        parameters: plan.fixed_coordinate_labels(),
        chart: plan.fixed_chart_description(),
        expectation: "not evaluated: every evaluation point failed".into(),
        random_effect_treatment: "not evaluated".into(),
        observation_model: "not evaluated".into(),
        censoring_treatment: "not evaluated".into(),
        missing_treatment: "not evaluated".into(),
        regularization: 0.0,
        factorization_status: "not evaluated".into(),
        endpoint_support: endpoint_support(plan),
        stochastic: None,
        positive_semidefinite_by_construction: psd_by_construction(kind),
    }
}

fn limitations(
    declaration: &OperatorDeclaration,
    request: &IdentifiabilityRequest,
    points: &[PointAssessment],
    probe: Option<&AmbiguityProbeReport>,
) -> Vec<String> {
    let mut notes = vec![
        format!(
            "Every statement is local to the tested point(s) and to the operator {} in the chart \
             `{}`; rank is chart-invariant under a smooth non-singular reparameterization, while \
             eigenvalues, condition numbers, loadings and the weak cutoff are chart- and \
             scale-dependent.",
            serde_name(declaration.kind),
            declaration.chart
        ),
        "A full-rank result at a point does not establish global uniqueness: two separated \
         parameter points (for example a flip-flop pair) can each be locally regular. Only a \
         bounded alternative-solution probe can flag that, and it is numerical evidence, not a \
         proof that all alternatives were found."
            .into(),
        "This is not a structural identifiability theorem and does not use a continuous noise-free \
         input/output analysis; it is not a finite-sample precision claim."
            .into(),
        "The null and weak cutoffs are declared calibration choices, not scientific constants, and \
         their resolved absolute values are in each point's spectrum."
            .into(),
    ];
    if request.mode == AssessmentMode::PreFitDesign {
        notes.push(
            "Pre-fit mode examines the design only: realized observation values are never used, \
             missing and excluded records contribute zero information but are counted."
                .into(),
        );
    }
    if request.operator == OperatorSpec::EtaZeroExpectedFim
        || request.operator == OperatorSpec::LatentZeroExpectedFim
    {
        notes.push(format!(
            "Random-effect treatment: {}. A direction that is null for an individual at the \
             zero latent vector is not thereby unidentifiable at the population level, where the \
             declared random-effect distribution also constrains it; this screen does not claim \
             either.",
            declaration.random_effect_treatment
        ));
    }
    match (&request.ambiguity_probe, probe) {
        (None, _) => notes.push(
            "The bounded alternative-solution probe was not requested, so separated alternatives \
             (for example a flip-flop pair) have not been searched for; a locally full-rank result \
             does not address them."
                .into(),
        ),
        (Some(_), Some(report)) => notes.push(format!(
            "The alternative-solution probe searched a bounded chart box from {} start(s) and \
             compared eta-zero predictions at the supplied design only; it found {} candidate(s). \
             It cannot show that no other alternative exists.",
            report.starts_run,
            report.candidates.len()
        )),
        (Some(_), None) => notes.push(
            "The alternative-solution probe was requested but could not run; see the report \
             diagnostics. No statement about separated alternatives is made."
                .into(),
        ),
    }
    if points.len() < 2 {
        notes.push(
            "Only one evaluation point was assessed, so no point-robustness audit exists: a rank \
             result at one point can be a special-point artifact."
                .into(),
        );
    }
    if declaration.stochastic.is_some() {
        notes.push(
            "The Monte Carlo operator is an estimate: its eigenvalue uncertainty is a conservative \
             bound, and an eigenvalue whose interval overlaps a cutoff is indeterminate."
                .into(),
        );
    }
    if points.iter().any(|p| p.contributions_unavailable.is_some()) {
        notes.push(
            "Where no additive per-record decomposition exists the report says so instead of \
             attributing; operator-level subspaces are still reported."
                .into(),
        );
    }
    notes
}

/// Random effects that act on a fixed effect lying (mostly) in the null or weak subspace.
fn random_effect_flags(
    plan: &ExecutableModelPlan,
    point: &PointAssessment,
    declaration: &OperatorDeclaration,
    request: &IdentifiabilityRequest,
) -> Vec<RandomEffectFlag> {
    let labels = plan.free_fixed_coordinate_labels();
    let ids = plan.free_fixed_parameter_ids();
    let deficient = |label: &str| -> Option<f64> {
        point
            .membership
            .iter()
            .find(|m| m.parameter == label)
            .map(|m| m.null + m.weak)
    };
    let targets = crate::structure::random_effect_targets(plan);
    let mut flags = Vec::new();
    for (eta_index, eta) in plan.eta_ids.iter().enumerate() {
        let Some(fixed_ids) = targets.get(&eta.0) else {
            continue;
        };
        let mut fixed_effects = Vec::new();
        for (id, label) in ids.iter().zip(&labels) {
            if fixed_ids.contains(&id.0) {
                if let Some(mass) = deficient(label) {
                    fixed_effects.push(FixedEffectMembership {
                        parameter: label.clone(),
                        deficient_membership: mass,
                    });
                }
            }
        }
        if !fixed_effects
            .iter()
            .any(|f| f.deficient_membership >= request.deficient_membership_threshold)
        {
            continue;
        }
        let variance_label = format!("omega_log_cholesky_{eta_index}_{eta_index}");
        let variance_mass = declaration
            .parameters
            .contains(&variance_label)
            .then(|| deficient(&variance_label))
            .flatten();
        flags.push(RandomEffectFlag {
            random_effect: eta.0.clone(),
            fixed_effects,
            variance_coordinate: variance_mass.map(|_| variance_label),
            variance_deficient_membership: variance_mass,
            message: format!(
                "random effect {} acts on a fixed effect that is null or weakly informed under \
                 this operator, so its variance is not identified separately from that location: \
                 a fitted variance can drift (to zero or very large) without the data objecting. \
                 This is a structural flag from the individual-parameter expressions, not a proof.",
                eta.0
            ),
        });
    }
    flags
}
