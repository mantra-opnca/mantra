//! Covariate screening by a score test at a fitted null (issue #85): which candidate
//! covariate–parameter terms are worth fitting, decided before any candidate is fitted.
//!
//! Each candidate is the fitted null package with one `add_covariate_term` (coefficients at zero,
//! so its model *is* the null) and is scored by `mantra-information`'s score test: the efficient
//! score of its coefficients and their efficient information against every free null coordinate,
//! under the declared information (the Laplace expected information's score outer product unless
//! the request names another), with the robust statistic beside it. A candidate is refused by name
//! before evaluation, fails with its subjects named, or is evaluated; an evaluated candidate is
//! qualified only where the null and its own information are regular points (the no-ridge
//! spectrum of issue #106, every mode search converged, no subject failed). The gate reads only
//! qualified candidates, adjusts over the whole declared family, and every denominator is in the
//! report. Nothing is fitted unless `confirm` asks, and then only after the gate, labelled as a
//! post-selection comparison.
//!
//! The reference distribution is the first-order asymptotic chi-square; whether it holds at a
//! given design is issue #195's question, not a claim of this screen.

pub mod attribution;
pub mod candidates;
pub mod null;
pub mod report;
pub mod request;

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{apply_operations, CovariateTerm, Gate, TransformOperation};
use mantra_data::SegmentedPopulation;
use mantra_exec::Axis;
use mantra_fit::chart_units::{laplace_closure_chart_units, ChartUnit};
use mantra_fit::uncertainty::{compile_with_held, validate_fit_structure};
use mantra_fit::{spectrum_without_ridge, MetricOutcome};
use mantra_information::score_shapes::{score_inputs, NullShape};
use mantra_information::score_test::{
    ScoreInformationForm, ScoreInputs, ScoreTestPartition, SCORE_TEST_REFERENCE_DISTRIBUTION,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

pub use attribution::{Attribution, FormAttribution, ProjectionRelation};
pub use candidates::{declared_chart, ChartSource, CovariateFacts, Refusal, ResolvedForm};
pub use null::NullFit;
pub use report::{
    CandidateGate, CandidateOutcome, CandidateReport, ConfirmCounts, ConfirmOutcome, ConfirmRecord,
    Counts, CovariateScreeningReport, GateDecision, NullRecord, COVARIATE_SCREENING_REPORT_SCHEMA,
};
pub use request::{
    default_information, CandidateSpec, ConfirmSelect, ConfirmSpec, CovariateScreeningRequest,
    Evaluation, FormSpec, GateReference, GateRule, GateStatistic, KnotSpec, Multiplicity,
    COVARIATE_SCREENING_REQUEST_SCHEMA, DEFAULT_CONDITIONAL_HESSIAN_FLAG_BELOW, DEFAULT_SEED,
    DEFAULT_VIRTUAL_SUBJECTS,
};

/// A screen's report and the package of every candidate that has one, by candidate id (what a
/// bundle writes beside the report).
#[derive(Debug, Clone)]
pub struct CovariateScreen {
    pub report: CovariateScreeningReport,
    pub candidate_packages: Vec<(String, Vec<u8>)>,
}

/// A candidate's package and plan.
struct Built {
    bytes: Vec<u8>,
    hash: String,
    plan: ExecutableModelPlan,
}

/// The evaluation of a candidate.
enum Scored {
    Failed(String),
    Evaluated(Box<mantra_information::score_test::ScoreTestEvaluation>),
}

fn quadratic_through_factor(matrix: &[Vec<f64>], vector: &[f64]) -> Option<f64> {
    let factor = mantra_model::cholesky(matrix).ok()?;
    let solution = mantra_engine::solve_cholesky(&factor, vector).ok()?;
    Some(vector.iter().zip(&solution).map(|(a, b)| a * b).sum())
}

/// The null's record from its own evaluation.
fn null_record(
    fit: &NullFit,
    plan: &ExecutableModelPlan,
    evaluation: &ScoreInputs,
    operator: &str,
) -> Result<NullRecord> {
    let mut unqualified_because = Vec::new();
    if !fit.converged {
        unqualified_because.push("the null fit did not converge".to_string());
    }
    if fit.conditional_hessian_audit.is_some() {
        unqualified_because.push(
            "the null fit's conditional-Hessian audit names a block (issue #271)".to_string(),
        );
    }
    if evaluation.block_evaluations.is_some() {
        unqualified_because.push(
            "a conditional-mode search at the null stopped short or was damped (issue #283)"
                .to_string(),
        );
    }
    if !evaluation.failed_subjects.is_empty() {
        unqualified_because.push(format!(
            "{} subject(s) failed at the null",
            evaluation.failed_subjects.len()
        ));
    }
    if let Some(flagged) = &evaluation.flagged_information {
        unqualified_because.extend(flagged.unqualified_because.iter().cloned());
    }
    let (coordinates, stationarity, metric_spectrum) = match &evaluation.inputs {
        Some(inputs) => {
            let spectrum = laplace_closure_chart_units(plan).and_then(|units| {
                spectrum_without_ridge(
                    operator,
                    inputs.parameters.clone(),
                    &inputs.information,
                    &units,
                )
            });
            let spectrum = match spectrum {
                Ok(spectrum) => {
                    if spectrum.outcome != MetricOutcome::PositiveDefinite {
                        unqualified_because.push(format!(
                            "the {operator} is not positive definite with full rank ({:?})",
                            spectrum.outcome
                        ));
                    }
                    Some(spectrum)
                }
                Err(error) => {
                    unqualified_because.push(format!("the {operator} has no spectrum: {error}"));
                    None
                }
            };
            (
                inputs.parameters.clone(),
                quadratic_through_factor(&inputs.information, &inputs.score),
                spectrum,
            )
        }
        None => (Vec::new(), None, None),
    };
    Ok(NullRecord {
        fit_objective: fit.objective,
        fit_converged: fit.converged,
        optimizer: fit.optimizer.clone(),
        held: fit.held.clone(),
        coordinates,
        stationarity,
        metric_spectrum,
        conditional_hessian_audit: fit.conditional_hessian_audit.clone(),
        block_evaluations: evaluation.block_evaluations.clone(),
        flagged_information: evaluation.flagged_information.clone(),
        failed_subjects: evaluation.failed_subjects.clone(),
        qualified: unqualified_because.is_empty(),
        unqualified_because,
    })
}

fn build(
    source: &[u8],
    operations: &[TransformOperation],
    fit: &NullFit,
    population: &SegmentedPopulation,
) -> std::result::Result<Built, String> {
    let transformed =
        apply_operations(source, operations, Gate::Load).map_err(|error| error.to_string())?;
    if let Some(error) = transformed.compile_error {
        return Err(error);
    }
    let package = load_model_package(&transformed.bytes)
        .map_err(|error| error.to_string())?
        .package;
    let plan =
        compile_with_held(&package, fit.held.as_ref(), population).map_err(|e| e.to_string())?;
    Ok(Built {
        hash: package.semantic_hash().map_err(|e| e.to_string())?,
        bytes: transformed.bytes,
        plan,
    })
}

/// What a confirmation fit reports, from whichever fitter the null's shape needs.
struct ConfirmedFit {
    objective: f64,
    converged: bool,
    model: mantra_model::ScientificModel,
    conditional_hessian_audit: Option<mantra_fit::ConditionalHessianAudit>,
}

/// Fits a candidate with the fitter of its shape: `mantra fit`'s optimizer for a single-level or
/// mixture plan (under the null's own objective, carried in `config`), and the occasion, group,
/// group-occasion and group-chain fitters with their own log-determinant treatments otherwise.
fn confirm_fit(
    shape: NullShape,
    optimizer: mantra_fit::OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &mantra_fit::FitConfig,
) -> Result<ConfirmedFit> {
    // A structured null is fitted by its structure's trust-region fitter, which `rtr` names.
    let optimizer = match shape {
        NullShape::SingleLevel | NullShape::Mixture => optimizer,
        _ => mantra_fit::OptimizerKind::Rtr,
    };
    let fit = mantra_fit::fit_any(
        optimizer,
        plan,
        population,
        policy,
        config,
        &Default::default(),
    )?;
    Ok(ConfirmedFit {
        objective: fit.objective(),
        converged: fit.converged(),
        model: fit.model().clone(),
        conditional_hessian_audit: fit.conditional_hessian_audit().cloned(),
    })
}

/// Holm's step-down, Bonferroni, or no adjustment, over a family of `family` candidates of which
/// `p_values` (by candidate index) were read.
fn adjust(
    p_values: &BTreeMap<usize, f64>,
    family: usize,
    rule: Multiplicity,
) -> BTreeMap<usize, f64> {
    let m = family as f64;
    match rule {
        Multiplicity::None => p_values.clone(),
        Multiplicity::Bonferroni => p_values
            .iter()
            .map(|(&i, &p)| (i, (m * p).min(1.0)))
            .collect(),
        Multiplicity::Holm => {
            let mut ordered: Vec<(usize, f64)> = p_values.iter().map(|(&i, &p)| (i, p)).collect();
            ordered.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            let mut running: f64 = 0.0;
            ordered
                .into_iter()
                .enumerate()
                .map(|(rank, (i, p))| {
                    running = running.max(((m - rank as f64) * p).min(1.0));
                    (i, running)
                })
                .collect()
        }
    }
}

/// Scores the request's candidates at the fitted null `fit` of `package` (see the module doc).
pub fn screen_covariates(
    package: &ModelPackage,
    fit: &NullFit,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &CovariateScreeningRequest,
) -> Result<CovariateScreen> {
    request.validate()?;
    package.validate()?;
    if let Some(digest) = &fit.population_prior {
        return Err(MantraError::Validation(format!(
            "the null is a maximum a posteriori fit under the population prior sha256:{digest}; a \
             score test is the likelihood's, at the likelihood's own fitted null, and is not \
             offered at a posterior mode (issue #202)"
        )));
    }
    if let Some(objective) = &fit.penalized {
        return Err(MantraError::Validation(
            mantra_fit::group_lasso::penalized_refusal(objective, "the covariate score screen"),
        ));
    }
    validate_fit_structure(&package.scientific_model, &fit.model, fit.held.as_ref())?;
    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let null_plan = compile_with_held(&fitted_package, fit.held.as_ref(), population)?;
    let shape = NullShape::of(&null_plan)?;
    // The null is qualified by its observed Hessian where its shape has one, by the request's
    // information otherwise.
    let (null_form, operator) = if shape.has_observed_hessian() {
        (
            ScoreInformationForm::ObservedHessian,
            "observed Hessian at the null".to_string(),
        )
    } else {
        (
            request.information.clone(),
            "declared information at the null".to_string(),
        )
    };
    let null_inputs = score_inputs(
        &null_plan,
        population,
        policy,
        &null_form,
        &fit.approximation,
        None,
    )?;
    let null = null_record(fit, &null_plan, &null_inputs, &operator)?;

    let source = serde_json::to_vec_pretty(&fitted_package)
        .map_err(|e| MantraError::Numerical(e.to_string()))?;
    let individual_parameters: BTreeSet<String> = fit
        .model
        .individual_parameters
        .iter()
        .map(|p| p.id.0.clone())
        .collect();
    let mut declared_ids: BTreeSet<String> = individual_parameters.clone();
    declared_ids.extend(fit.model.parameters.iter().map(|p| p.id.0.clone()));
    let bounded_parameters: BTreeSet<String> = fit
        .model
        .bounded_variability
        .iter()
        .map(|d| d.parameter.0.clone())
        .collect();
    let mut expanded = candidates::expand(
        &request.candidates,
        population,
        &individual_parameters,
        &bounded_parameters,
        &declared_ids,
    );
    // A covariate a candidate reads must not share an id with a model parameter: the engine
    // refuses that binding for every subject, which would surface only as every subject failing.
    for candidate in expanded.iter_mut().filter(|c| c.refusal.is_none()) {
        if fit
            .model
            .parameters
            .iter()
            .any(|p| p.id.0 == candidate.covariate)
        {
            candidate.operation = None;
            candidate.refusal = Some(candidates::Refusal::new(
                "covariate_parameter_collision",
                format!(
                    "covariate `{}` has the id of a model parameter; rename one of them",
                    candidate.covariate
                ),
            ));
        }
    }

    // Each candidate's own package; a candidate whose package does not compile is refused.
    let built: Vec<Option<Built>> = mantra_exec::map_outer(
        Axis::Candidate,
        policy.num_threads,
        expanded.len(),
        |index| {
            let candidate = &expanded[index];
            candidate
                .operation
                .as_ref()
                .map(|operation| build(&source, std::slice::from_ref(operation), fit, population))
        },
    )?
    .into_iter()
    .zip(expanded.iter_mut())
    .map(|(result, candidate)| match result {
        Some(Ok(built)) => Some(built),
        Some(Err(message)) => {
            candidate.refusal = Some(Refusal::new("compile_failed", message));
            None
        }
        None => None,
    })
    .collect();

    let partition_of = |index: usize, excluded: Vec<String>| ScoreTestPartition {
        tested: expanded[index].coefficients.clone(),
        excluded,
    };
    let reference = request.gate.reference.weighted_request(request.gate.alpha);
    let scored: Vec<Option<Scored>> = match request.evaluation {
        Evaluation::PerCandidate => mantra_exec::map_outer(
            Axis::Candidate,
            policy.num_threads,
            expanded.len(),
            |index| {
                let built = built[index].as_ref()?;
                Some(
                    match score_inputs(
                        &built.plan,
                        population,
                        policy,
                        &request.information,
                        &fit.approximation,
                        None,
                    )
                    .and_then(|inputs| {
                        inputs.test_with_reference(
                            &partition_of(index, Vec::new()),
                            reference.as_ref(),
                        )
                    }) {
                        Ok(evaluation) => Scored::Evaluated(Box::new(evaluation)),
                        Err(error) => Scored::Failed(error.to_string()),
                    },
                )
            },
        )?,
        Evaluation::Envelope => {
            let live: Vec<usize> = (0..expanded.len())
                .filter(|&i| built[i].is_some())
                .collect();
            let operations: Vec<TransformOperation> = live
                .iter()
                .filter_map(|&i| expanded[i].operation.clone())
                .collect();
            let envelope = build(&source, &operations, fit, population).and_then(|built| {
                score_inputs(
                    &built.plan,
                    population,
                    policy,
                    &request.information,
                    &fit.approximation,
                    None,
                )
                .map_err(|e| e.to_string())
            });
            (0..expanded.len())
                .map(|index| {
                    built[index].as_ref()?;
                    Some(match &envelope {
                        Err(message) => {
                            Scored::Failed(format!("the envelope evaluation failed: {message}"))
                        }
                        Ok(inputs) => {
                            let excluded = live
                                .iter()
                                .filter(|&&j| j != index)
                                .flat_map(|&j| expanded[j].coefficients.clone())
                                .collect();
                            match inputs.test_with_reference(
                                &partition_of(index, excluded),
                                reference.as_ref(),
                            ) {
                                Ok(evaluation) => Scored::Evaluated(Box::new(evaluation)),
                                Err(error) => Scored::Failed(error.to_string()),
                            }
                        }
                    })
                })
                .collect()
        }
    };

    // Candidate reports, qualification and the gate.
    let mut reports: Vec<CandidateReport> = Vec::with_capacity(expanded.len());
    let mut gate_p: BTreeMap<usize, f64> = BTreeMap::new();
    for (index, candidate) in expanded.iter().enumerate() {
        let mut report = CandidateReport {
            id: candidate.id.clone(),
            individual_parameter: candidate.individual_parameter.clone(),
            covariate: candidate.covariate.clone(),
            entry: candidate.entry,
            form: candidate.form.clone(),
            coefficients: candidate.coefficients.clone(),
            candidate_model_hash: built[index].as_ref().map(|b| b.hash.clone()),
            outcome: CandidateOutcome::Refused,
            refusal: candidate.refusal.clone(),
            error: None,
            failed_subjects: Vec::new(),
            score: None,
            weighted_reference: None,
            efficient_information_spectrum: None,
            block_evaluations: None,
            flagged_information: None,
            qualified: false,
            unqualified_because: Vec::new(),
            gate: CandidateGate {
                p_value: None,
                adjusted_p_value: None,
                decision: GateDecision::NotDecided,
            },
            confirm: None,
        };
        match &scored[index] {
            None => {}
            Some(Scored::Failed(message)) => {
                report.outcome = CandidateOutcome::EvaluationFailed;
                report.error = Some(message.clone());
            }
            Some(Scored::Evaluated(evaluation)) => {
                report.block_evaluations = evaluation.block_evaluations.clone();
                report.flagged_information = evaluation.flagged_information.clone();
                report.failed_subjects = evaluation.failed_subjects.clone();
                match &evaluation.result {
                    None => {
                        report.outcome = CandidateOutcome::EvaluationFailed;
                        report.error = Some(format!(
                            "{} subject(s) failed at the null point: no statistic is summed over \
                             the rest",
                            evaluation.failed_subjects.len()
                        ));
                    }
                    Some(result) => {
                        report.outcome = CandidateOutcome::Evaluated;
                        let k = result.tested.len();
                        let spectrum = spectrum_without_ridge(
                            &format!("efficient information of {}", candidate.id),
                            result.tested.clone(),
                            &result.efficient_information,
                            &vec![ChartUnit::OwnEntry; k],
                        )
                        .ok();
                        let mut because = null
                            .unqualified_because
                            .iter()
                            .map(|reason| format!("null: {reason}"))
                            .collect::<Vec<_>>();
                        if evaluation.block_evaluations.is_some() {
                            because.push(
                                "a conditional-mode search stopped short or was damped (issue \
                                 #283)"
                                    .into(),
                            );
                        }
                        if let Some(flagged) = &evaluation.flagged_information {
                            because.extend(flagged.unqualified_because.iter().cloned());
                        }
                        let p = match request.gate.statistic {
                            GateStatistic::Information => {
                                match &spectrum {
                                    Some(s) if s.outcome == MetricOutcome::PositiveDefinite => {}
                                    Some(s) => because.push(format!(
                                        "the efficient information is not positive definite \
                                         with full rank ({:?})",
                                        s.outcome
                                    )),
                                    None => because
                                        .push("the efficient information has no spectrum".into()),
                                }
                                if let Some(reason) = &result.withheld {
                                    because.push(reason.clone());
                                }
                                match &evaluation.weighted_reference {
                                    None => result.p_value,
                                    Some(weighted) => {
                                        if let Some(reason) = &weighted.withheld {
                                            because.push(format!("weighted reference: {reason}"));
                                        }
                                        report.weighted_reference = Some(weighted.clone());
                                        weighted.p_value
                                    }
                                }
                            }
                            GateStatistic::Robust => {
                                if let Some(reason) = &result.robust.withheld {
                                    because.push(reason.clone());
                                }
                                result.robust.p_value
                            }
                        };
                        report.efficient_information_spectrum = spectrum;
                        report.qualified = because.is_empty() && p.is_some();
                        report.unqualified_because = because;
                        report.gate.p_value = p;
                        if report.qualified {
                            gate_p.insert(index, p.expect("qualified"));
                        }
                        report.score = Some(result.clone());
                    }
                }
            }
        }
        reports.push(report);
    }
    let family_size = expanded.len();
    let adjusted = adjust(&gate_p, family_size, request.gate.multiplicity);
    for (index, report) in reports.iter_mut().enumerate() {
        if let Some(&p) = adjusted.get(&index) {
            report.gate.adjusted_p_value = Some(p);
            report.gate.decision = if p <= request.gate.alpha {
                GateDecision::Passed
            } else {
                GateDecision::NotPassed
            };
        }
    }

    // Attribution against each evaluated spline.
    let mut attribution = Vec::new();
    let mut groups: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for (index, candidate) in expanded.iter().enumerate() {
        groups
            .entry((
                candidate.individual_parameter.clone(),
                candidate.covariate.clone(),
                format!("{:?}", candidate.entry),
            ))
            .or_default()
            .push(index);
    }
    for indices in groups.values() {
        let statistic_of = |i: usize| reports[i].score.as_ref().and_then(|s| s.statistic);
        let Some(&spline) = indices.iter().find(|&&i| {
            reports[i].qualified
                && matches!(
                    expanded[i].form.term,
                    Some(CovariateTerm::RestrictedCubicSpline { .. })
                )
        }) else {
            continue;
        };
        let Some(facts) = CovariateFacts::of(population, &expanded[spline].covariate) else {
            continue;
        };
        let spline_score = reports[spline].score.as_ref().expect("qualified");
        let spline_evaluated = attribution::Evaluated {
            id: &expanded[spline].id,
            term: expanded[spline].form.term.as_ref().expect("evaluated"),
            statistic: spline_score.statistic,
        };
        let forms: Vec<attribution::Evaluated<'_>> = indices
            .iter()
            .filter(|&&i| i != spline)
            .filter_map(|&i| {
                let term = expanded[i].form.term.as_ref()?;
                if matches!(term, CovariateTerm::TreatmentContrasts { .. }) {
                    return None;
                }
                Some(attribution::Evaluated {
                    id: &expanded[i].id,
                    term,
                    statistic: statistic_of(i),
                })
            })
            .collect();
        if let Some(record) = attribution::attribute(
            &expanded[spline].individual_parameter,
            &expanded[spline].covariate,
            expanded[spline].entry,
            (
                &spline_evaluated,
                &spline_score.efficient_score,
                &spline_score.efficient_information,
            ),
            &forms,
            &facts,
        ) {
            attribution.push(record);
        }
    }

    // Confirmation fits, after the gate.
    let mut confirm_counts = None;
    if let Some(confirm) = &request.confirm {
        let selected: Vec<usize> = match confirm.select {
            ConfirmSelect::Passed => (0..reports.len())
                .filter(|&i| reports[i].gate.decision == GateDecision::Passed)
                .collect(),
            ConfirmSelect::Top { count } => {
                let mut ranked: Vec<(usize, f64)> = gate_p.iter().map(|(&i, &p)| (i, p)).collect();
                ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                ranked.into_iter().take(count).map(|(i, _)| i).collect()
            }
        };
        let config = confirm.fit.config(fit.approximation);
        let records: Vec<ConfirmRecord> = mantra_exec::map_outer(
            Axis::Candidate,
            policy.num_threads,
            selected.len(),
            |position| {
                let index = selected[position];
                let plan = &built[index].as_ref().expect("evaluated").plan;
                match confirm_fit(shape, confirm.optimizer, plan, population, policy, &config) {
                    Err(error) => ConfirmRecord {
                        selection: "post_selection_exploratory".into(),
                        outcome: ConfirmOutcome::Failed,
                        objective: None,
                        two_delta_nll: None,
                        estimates: BTreeMap::new(),
                        conditional_hessian_audit: None,
                        error: Some(error.to_string()),
                    },
                    Ok(result) => {
                        let two_delta_nll = 2.0 * (fit.objective - result.objective);
                        let outcome = if !result.converged {
                            ConfirmOutcome::NotConverged
                        } else if two_delta_nll < 0.0 {
                            ConfirmOutcome::AboveNull
                        } else {
                            ConfirmOutcome::Converged
                        };
                        let estimates = result
                            .model
                            .parameters
                            .iter()
                            .filter(|p| expanded[index].coefficients.contains(&p.id.0))
                            .map(|p| (p.id.0.clone(), p.value))
                            .collect();
                        ConfirmRecord {
                            selection: "post_selection_exploratory".into(),
                            outcome,
                            objective: Some(result.objective),
                            two_delta_nll: Some(two_delta_nll),
                            estimates,
                            conditional_hessian_audit: result.conditional_hessian_audit,
                            error: None,
                        }
                    }
                }
            },
        )?;
        let mut counts = ConfirmCounts::default();
        for (&index, record) in selected.iter().zip(records) {
            counts.attempted += 1;
            match record.outcome {
                ConfirmOutcome::Converged => counts.converged += 1,
                ConfirmOutcome::NotConverged => counts.not_converged += 1,
                ConfirmOutcome::Failed => counts.failed += 1,
                ConfirmOutcome::AboveNull => counts.above_null += 1,
            }
            reports[index].confirm = Some(record);
        }
        confirm_counts = Some(counts);
    }

    let count = |predicate: &dyn Fn(&CandidateReport) -> bool| {
        reports.iter().filter(|r| predicate(r)).count()
    };
    let counts = Counts {
        declared: reports.len(),
        refused: count(&|r| r.outcome == CandidateOutcome::Refused),
        evaluation_failed: count(&|r| r.outcome == CandidateOutcome::EvaluationFailed),
        evaluated: count(&|r| r.outcome == CandidateOutcome::Evaluated),
        qualified: count(&|r| r.qualified),
        unqualified: count(&|r| r.outcome == CandidateOutcome::Evaluated && !r.qualified),
        passed: count(&|r| r.gate.decision == GateDecision::Passed),
        not_passed: count(&|r| r.gate.decision == GateDecision::NotPassed),
        not_decided: count(&|r| r.gate.decision == GateDecision::NotDecided),
        confirm: confirm_counts,
    };
    let mut diagnostics = Vec::new();
    if !null.qualified {
        diagnostics.push(format!(
            "the null is not a regular fitted point ({}): no candidate is qualified",
            null.unqualified_because.join("; ")
        ));
    }
    if let Some(report) = &null.block_evaluations {
        diagnostics.extend(report.messages.iter().cloned());
    }
    if counts.confirm.is_some() {
        diagnostics.push(
            "confirmation fits are post-selection: the candidates were fitted because the screen \
             chose them, so their 2 dNLL is exploratory, not a calibrated test"
                .into(),
        );
    }
    let candidate_packages = expanded
        .iter()
        .zip(&built)
        .filter_map(|(candidate, built)| {
            built
                .as_ref()
                .map(|b| (candidate.id.clone(), b.bytes.clone()))
        })
        .collect();
    Ok(CovariateScreen {
        report: CovariateScreeningReport {
            schema_version: COVARIATE_SCREENING_REPORT_SCHEMA.into(),
            objective: fit.objective_name(),
            source_model_hash,
            fitted_model_hash,
            request: request.clone(),
            null,
            reference_distribution: SCORE_TEST_REFERENCE_DISTRIBUTION.into(),
            family_size,
            candidates: reports,
            attribution,
            counts,
            diagnostics,
        },
        candidate_packages,
    })
}
