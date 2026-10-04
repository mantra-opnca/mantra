//! Orchestration of the local design screen (issue #61, stage 1): evaluate the named operator at
//! each requested point through the compiled plan, classify its directions, and attribute the
//! resolved subspaces to endpoints, record states, subjects and time windows where the operator
//! decomposes additively.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_information::{
    classify_record_state, information_decomposition, monte_carlo_expected_fim_with_scores,
    InformationDecomposition, InformationKind, InformationMatrix, MonteCarloInformationConfig,
    RecordInformationContribution,
};
use mantra_model::{ExecutableModelPlan, ExpectedInformationSupport, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status, SubjectId};

use crate::classify::{analyze_matrix, MatrixAnalysis, StochasticInput};
use crate::linalg::projected_trace;
use crate::report::*;
use crate::request::{
    AssessmentMode, CensoringTreatment, EvaluationPointSpec, IdentifiabilityRequest, OperatorSpec,
    TimeWindow,
};

/// Step handed to the information dispatcher; every operator used here is exact so it is ignored.
const UNUSED_STEP: f64 = 1e-6;
/// Closure error above which record contributions are not trusted to add up to the operator.
const CLOSURE_TOLERANCE: f64 = 1e-6;
const SINGLE_ENDPOINT: &str = "(the single declared endpoint)";
const NO_ENDPOINT: &str = "(non-observation record)";
const OUTSIDE_WINDOWS: &str = "(outside declared windows)";

/// An operator evaluated at one point, before classification.
struct Evaluated {
    information: InformationMatrix,
    replicate_scores: Option<(Vec<Vec<f64>>, f64)>,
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

    let mut points = Vec::with_capacity(specs.len());
    let mut declaration: Option<OperatorDeclaration> = None;
    for (index, spec) in specs.iter().enumerate() {
        let (source, point_plan) = point_plan(plan, spec, request.mode)?;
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
    let state = overall_state(&points);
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
    let limitations = limitations(&declaration, request, &points);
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
        diagnostics: Vec::new(),
        limitations,
    })
}

fn require_pre_fit_operator(request: &IdentifiabilityRequest) -> Result<()> {
    if request.mode == AssessmentMode::PreFitDesign
        && matches!(
            request.operator,
            OperatorSpec::LaplaceObservedHessian
                | OperatorSpec::ConditionalGaussNewton
                | OperatorSpec::ScoreOuterProduct
        )
    {
        return Err(MantraError::Validation(
            "laplace_observed_hessian, conditional_gauss_newton and score_outer_product are \
             realized-data operators; they belong to mode post_fit"
                .into(),
        ));
    }
    Ok(())
}

fn point_plan(
    plan: &ExecutableModelPlan,
    spec: &EvaluationPointSpec,
    mode: AssessmentMode,
) -> Result<(String, Result<ExecutableModelPlan>)> {
    match spec {
        EvaluationPointSpec::Anchor => {
            let source = match mode {
                AssessmentMode::PreFitDesign => "package_values",
                AssessmentMode::PostFit => "fitted_values",
            };
            Ok((source.into(), Ok(plan.clone())))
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
            Ok((
                format!("explicit:{label}"),
                plan.with_free_fixed_coordinates(&values),
            ))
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

    let evaluated = match evaluate_operator(&request.operator, &plan, population, policy) {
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
    let closed_form = !matches!(request.operator, OperatorSpec::MonteCarloExpectedFim { .. });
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
        let censored = point.record_counts.get("censored").copied().unwrap_or(0);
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
                scores,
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
            | InformationKind::PopulationMixtureLaplaceNllObservedHessian
    )
}

fn evaluate_operator(
    operator: &OperatorSpec,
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
            if !plan.held_fixed_parameter_ids.is_empty() {
                return Err(MantraError::Unsupported(
                    "monte_carlo_expected_fim does not yet support held fixed-effect parameters"
                        .into(),
                ));
            }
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
                replicate_scores: Some((scores, *interval_half_width_se)),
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
        OperatorSpec::LaplaceObservedHessian
        | OperatorSpec::ConditionalGaussNewton
        | OperatorSpec::ScoreOuterProduct => Err(MantraError::Unsupported(
            "post-fit operators are evaluated through `assess_fitted`".into(),
        )),
    }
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

fn additive_records(kind: InformationKind) -> bool {
    matches!(
        kind,
        InformationKind::IndividualExpectedFimAtEtaZero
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
    let trace_total: f64 = (0..n).map(|i| evaluated.information.values[i][i]).sum();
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
        let total = projected_trace(&evaluated.information.values, &basis);
        let share = |value: f64| -> Option<f64> {
            (total > (1e-12 * trace_total).max(f64::MIN_POSITIVE)).then_some(value / total)
        };
        let mut by_endpoint: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let mut by_state: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let mut by_subject: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let mut by_window: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for record in &evaluated.records {
            let projected = projected_trace(&record.values, &basis);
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
            if !request.time_windows.is_empty() {
                add(
                    &mut by_window,
                    window_label(&request.time_windows, record.time),
                );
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
        point.contributions.push(SubspaceContributions {
            class,
            dimension: basis.len(),
            total_projected_information: total,
            by_endpoint: rows(by_endpoint),
            by_record_state: rows(by_state),
            by_subject: rows(by_subject),
            by_time_window: rows(by_window),
        });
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

fn overall_state(points: &[PointAssessment]) -> IdentifiabilityState {
    use IdentifiabilityState::*;
    // A resolved null at any tested point is a positive finding and is not hidden by another
    // point's failure; otherwise a failed or indeterminate point caps the claim.
    if points
        .iter()
        .any(|p| p.state == LocallyUnidentifiableUnderDesign)
    {
        LocallyUnidentifiableUnderDesign
    } else if points.iter().any(|p| p.state == Indeterminate) {
        Indeterminate
    } else if points.iter().any(|p| p.state == WeaklyInformedUnderDesign) {
        WeaklyInformedUnderDesign
    } else {
        LocallyIdentifiedAtTestedPoints
    }
}

fn placeholder_declaration(
    plan: &ExecutableModelPlan,
    request: &IdentifiabilityRequest,
) -> OperatorDeclaration {
    let kind = match &request.operator {
        OperatorSpec::EtaZeroExpectedFim => InformationKind::IndividualExpectedFimAtEtaZero,
        OperatorSpec::LatentZeroExpectedFim => InformationKind::FixedEffectExpectedFimAtLatentZero,
        OperatorSpec::MonteCarloExpectedFim { .. } => InformationKind::MonteCarloExpectedFim,
        OperatorSpec::OmegaExpectedInformation => {
            InformationKind::OmegaExpectedInformationLogCholesky
        }
        OperatorSpec::ResidualExpectedInformation => {
            InformationKind::ResidualExpectedInformationLogPositive
        }
        OperatorSpec::LaplaceObservedHessian => {
            InformationKind::PopulationLaplaceNllObservedHessian
        }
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
