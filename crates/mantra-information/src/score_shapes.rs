//! The score and information of a null point for each plan shape a score test reads (issues #85,
//! #300): the single-level closure under `LaplaceContinuous` or `AdaptiveGaussHermiteContinuous`,
//! a population mixture under either, and the occasion, group, group-occasion and group-chain
//! closures under `LaplaceContinuous`. Each shape gives its own exact score where it has one (the
//! occasion and group closures' log-determinant gradients are the declared treatments their
//! fitters use, and are named as such) and only the information forms it has: the observed Hessian
//! of its own objective (single-level and mixture), the score outer product by Monte Carlo
//! (every Laplace shape), the Laplace expected Hessian and the first-order information
//! (single-level Laplace). Any other pairing is refused by name, never substituted.

use std::collections::BTreeMap;

use crate::block_evaluations::report as block_report;
use crate::first_order_marginal::first_order_fisher_rao_information;
use crate::laplace_expected::{laplace_expected_information_with_rule, LaplaceInformationForm};
use crate::population_conditional_nll_closure::{
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    require_single_level_laplace_closure, theta_parameter_names,
};
use crate::score_test::{
    FlaggedInformation, ScoreInformationForm, ScoreInputs, ScoreTestDeclaration, ScoreTestInputs,
    SCORE_TEST_NUISANCE_TREATMENT, SCORE_TEST_REFERENCE_DISTRIBUTION,
};
use crate::{
    BlockEvaluation, BlockEvaluationReport, BlockEvaluations, BlockKind, BlockReader,
    InformationKind, MonteCarloScoreInformation,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectModeCache;
use mantra_model::{
    AgqSpec, ExecutableModelPlan, LogDetHessianModel, MarginalApproximation, RuntimePolicy,
    UnidentifiableEtaPolicy,
};
use mantra_types::{MantraError, Result};

const ENTRY: &str = "score_test";

/// The log-determinant step of the group closures, the one their fitters and Monte Carlo score
/// information use.
pub const GROUP_LOGDET_STEP: f64 = 1e-4;

/// What a null plan is, for a score test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullShape {
    SingleLevel,
    Mixture,
    Occasion,
    Group,
    GroupOccasion,
    GroupChain,
}

impl NullShape {
    /// The null's shape: a population mixture, or the plan's latent structure
    /// (`mantra_engine::latent_structure`, the classification every fit routes by).
    pub fn of(model: &ExecutableModelPlan) -> Result<Self> {
        if model.population_mixture.is_some() {
            return Ok(Self::Mixture);
        }
        Ok(match mantra_engine::latent_structure(model, ENTRY)? {
            mantra_engine::LatentStructure::SingleLevel => Self::SingleLevel,
            mantra_engine::LatentStructure::Occasion => Self::Occasion,
            mantra_engine::LatentStructure::Group => Self::Group,
            mantra_engine::LatentStructure::GroupChain => Self::GroupChain,
            mantra_engine::LatentStructure::GroupOccasion => Self::GroupOccasion,
            mantra_engine::LatentStructure::SegmentedOccasion => {
                return Err(MantraError::Unsupported(format!(
                    "{ENTRY}: a segmented occasion-level null (an inferred_occasion block, issue \
                     #293) has no score test: its objective sums over segmentations, whose score \
                     and information are not derived"
                )))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::SingleLevel => "single-level",
            Self::Mixture => "population-mixture",
            Self::Occasion => "occasion-level",
            Self::Group => "group-level",
            Self::GroupOccasion => "group- and occasion-level",
            Self::GroupChain => "group-chain",
        }
    }

    /// Whether an observed Hessian of the objective exists for this shape.
    pub fn has_observed_hessian(self) -> bool {
        matches!(self, Self::SingleLevel | Self::Mixture)
    }
}

fn kind_name(kind: &InformationKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| match value {
            serde_json::Value::String(name) => Some(name),
            other => other.as_object().and_then(|o| o.keys().next().cloned()),
        })
        .unwrap_or_else(|| format!("{kind:?}"))
}

fn refuse(shape: NullShape, objective: &str, form: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "{ENTRY}: a {} null under {objective} has no {form}; declare an information it has (the \
         observed Hessian for a single-level or mixture null, the score outer product by Monte \
         Carlo for a LaplaceContinuous null of any shape)",
        shape.name()
    ))
}

struct Declared {
    score: String,
    kind: String,
    expectation: String,
    chart: String,
    random_effect_treatment: String,
}

fn declaration(objective: &str, declared: Declared) -> ScoreTestDeclaration {
    ScoreTestDeclaration {
        objective: objective.to_string(),
        score: declared.score,
        information_kind: declared.kind,
        information_expectation: declared.expectation,
        chart: declared.chart,
        random_effect_treatment: declared.random_effect_treatment,
        nuisance_treatment: SCORE_TEST_NUISANCE_TREATMENT.into(),
        reference_distribution: SCORE_TEST_REFERENCE_DISTRIBUTION.into(),
    }
}

/// The Monte Carlo score information of a shape, held to its coordinates and its failures.
fn monte_carlo(
    information: MonteCarloScoreInformation,
    names: &[String],
    seed: u64,
) -> Result<(Vec<Vec<f64>>, String, Option<BlockEvaluationReport>)> {
    if information.parameters != names {
        return Err(MantraError::Numerical(format!(
            "{ENTRY}: the Monte Carlo score information's coordinates differ from the closure's"
        )));
    }
    if information.failed_subject_draws > 0 {
        return Err(MantraError::Numerical(format!(
            "{ENTRY}: {} of the Monte Carlo replicates' subject evaluations failed, so the score \
             outer product has no total",
            information.failed_subject_draws
        )));
    }
    Ok((
        information.values,
        format!(
            "Monte Carlo expectation over {} population replicates simulated at the null (seed \
             {seed}): sum over blocks of E[s s^T], each block's score under the closure's own \
             treatment",
            information.samples
        ),
        information.block_evaluations,
    ))
}

/// The score test's view of a null: every free coordinate's score and the declared information.
pub fn score_inputs(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    form: &ScoreInformationForm,
    approximation: &MarginalApproximation,
    cache: Option<&SubjectModeCache>,
) -> Result<ScoreInputs> {
    let shape = NullShape::of(model)?;
    let approximation = approximation.resolve();
    let spec: Option<AgqSpec> = match approximation {
        MarginalApproximation::LaplaceContinuous => None,
        MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension,
            grid_factor,
            anchor,
        } => Some(AgqSpec::new(nodes_per_dimension.get(), grid_factor).anchored(anchor)),
        MarginalApproximation::LaplaceExpectedCurvatureContinuous => {
            return Err(MantraError::Unsupported(format!(
                "{ENTRY}: a score test at a LaplaceExpectedCurvatureContinuous null is not built: \
                 its score and information operators are the Laplace and adaptive \
                 Gauss-Hermite ones (issue #222)"
            )));
        }
    };
    let objective = match &spec {
        None => approximation.objective_name().to_string(),
        Some(spec) => format!("{} ({})", approximation.objective_name(), spec.label()),
    };
    if spec.is_some() && !matches!(shape, NullShape::SingleLevel | NullShape::Mixture) {
        return Err(MantraError::Unsupported(format!(
            "{ENTRY}: {} has no {} closure",
            approximation.objective_name(),
            shape.name()
        )));
    }
    if policy.logdet_hessian != LogDetHessianModel::Exact && shape.has_observed_hessian() {
        if let ScoreInformationForm::ObservedHessian = form {
            return Err(MantraError::Validation(format!(
                "{ENTRY}: the runtime policy excludes the Laplace log-determinant's Hessian \
                 (`logdet_hessian: excluded`), so the closure's curvature is not the observed \
                 information of {objective}; rerun with the exact log-determinant Hessian"
            )));
        }
    }
    if policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore {
        return Err(MantraError::Validation(format!(
            "{ENTRY}: an unidentifiable-eta policy other than `ignore` projects random effects \
             away from their conditional modes, so the closure's score is not the score of \
             {objective}"
        )));
    }
    let mut capturing = policy.clone();
    capturing.capture_subject_failures = true;
    let samples_and_seed = |form: &ScoreInformationForm| match form {
        ScoreInformationForm::LaplaceExpected {
            form: LaplaceInformationForm::ScoreOuterProduct,
            draws,
            ..
        } => Some((draws.virtual_subjects, draws.seed)),
        _ => None,
    };
    let subjects = population.subjects.len();
    match shape {
        NullShape::SingleLevel => match &spec {
            None => single_level_laplace(model, population, policy, &capturing, form, cache),
            Some(spec) => {
                if !matches!(form, ScoreInformationForm::ObservedHessian) {
                    return Err(refuse(
                        shape,
                        &objective,
                        "expected or first-order information",
                    ));
                }
                let closure = crate::population_agq_nll_observed_hessian_cached(
                    model, population, &capturing, *spec, cache,
                )?;
                let names = theta_parameter_names(model);
                let hessian = closure.hessian.as_ref().ok_or_else(|| {
                    MantraError::Numerical(format!("{ENTRY}: the AGQ closure returned no Hessian"))
                })?;
                let mut collector = BlockEvaluations::default();
                let blocks: Vec<BlockEvaluation> = closure
                    .gradient
                    .subjects
                    .iter()
                    .map(|s| {
                        BlockEvaluation::of_search(
                            &s.subject.0,
                            !closure.unconverged_subjects.contains(&s.subject),
                        )
                    })
                    .collect();
                collector.record(blocks.clone());
                let block_evaluations = block_report(
                    &collector,
                    BlockKind::Subject,
                    subjects,
                    &blocks,
                    BlockReader::ScoreTest,
                );
                let failed: Vec<String> = closure
                    .failed_subjects
                    .iter()
                    .map(|s| s.0.clone())
                    .collect();
                if !failed.is_empty() {
                    return Ok(ScoreInputs::failed(subjects, failed, block_evaluations));
                }
                let matrix = &hessian.information;
                Ok(ScoreInputs::evaluated(
                    ScoreTestInputs {
                        parameters: names,
                        score: closure
                            .gradient
                            .gradient
                            .values
                            .iter()
                            .map(|g| -g)
                            .collect(),
                        subject_scores: closure
                            .gradient
                            .subjects
                            .iter()
                            .map(|s| s.values.iter().map(|g| -g).collect())
                            .collect(),
                        information: matrix.values.clone(),
                        declaration: declaration(
                            &objective,
                            Declared {
                                score: closure.gradient.gradient.random_effect_treatment.clone(),
                                kind: kind_name(&matrix.kind),
                                expectation: matrix.expectation.clone(),
                                chart: matrix.chart.clone(),
                                random_effect_treatment: matrix.random_effect_treatment.clone(),
                            },
                        ),
                    },
                    subjects,
                    block_evaluations,
                ))
            }
        },
        NullShape::Mixture => {
            let closure = match &spec {
                None => {
                    crate::population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                        model, population, &capturing, None,
                    )?
                }
                Some(spec) => crate::population_mixture_agq_nll_closure_cached(
                    model, population, &capturing, *spec, None,
                )?,
            };
            let mut names = theta_parameter_names(model);
            let weight_names = crate::mixture_weight_coordinate_names(model);
            names.extend(weight_names.iter().cloned());
            let weight_scores: BTreeMap<String, Vec<f64>> = closure
                .weight
                .as_ref()
                .map(|weight| {
                    weight
                        .subject_scores
                        .iter()
                        .map(|s| (s.subject.0.clone(), s.values.clone()))
                        .collect()
                })
                .unwrap_or_default();
            let mut score: Vec<f64> = closure
                .gradient
                .gradient
                .values
                .iter()
                .map(|g| -g)
                .collect();
            if let Some(weight) = &closure.weight {
                score.extend(weight.gradient.iter().map(|g| -g));
            }
            let subject_scores: Vec<Vec<f64>> = closure
                .gradient
                .subjects
                .iter()
                .map(|s| {
                    let mut values: Vec<f64> = s.values.iter().map(|g| -g).collect();
                    if let Some(weights) = weight_scores.get(&s.subject.0) {
                        values.extend(weights.iter().map(|g| -g));
                    } else {
                        values.extend(std::iter::repeat_n(0.0, weight_names.len()));
                    }
                    values
                })
                .collect();
            let classes = model
                .population_mixture
                .as_ref()
                .map_or(1, |mixture| mixture.classes.len());
            let mut collector = BlockEvaluations::default();
            let blocks = closure.block_evaluations();
            collector.record(blocks.clone());
            let block_evaluations = block_report(
                &collector,
                BlockKind::SubjectMixtureClass,
                subjects * classes,
                &blocks,
                BlockReader::ScoreTest,
            );
            let (information, declared) = match form {
                ScoreInformationForm::ObservedHessian => {
                    let decomposition = crate::mixture_hessian_with_weight_coordinates(
                        model, population, &closure,
                    )?;
                    let matrix = decomposition.information;
                    if matrix.parameters != names {
                        return Err(MantraError::Numerical(format!(
                            "{ENTRY}: the mixture Hessian's coordinates differ from the score's"
                        )));
                    }
                    let declared = Declared {
                        score: closure.gradient.gradient.random_effect_treatment.clone(),
                        kind: kind_name(&matrix.kind),
                        expectation: matrix.expectation.clone(),
                        chart: matrix.chart.clone(),
                        random_effect_treatment: matrix.random_effect_treatment.clone(),
                    };
                    (matrix.values, declared)
                }
                _ => {
                    let Some((samples, seed)) = samples_and_seed(form) else {
                        return Err(refuse(
                            shape,
                            &objective,
                            "Laplace expected Hessian or first-order information",
                        ));
                    };
                    if spec.is_some() || !weight_names.is_empty() {
                        return Err(refuse(
                            shape,
                            &objective,
                            "Monte Carlo score information over its fitted weights or under AGQ",
                        ));
                    }
                    let (values, expectation, _) = monte_carlo(
                        crate::monte_carlo_score_information(
                            model, population, policy, samples, seed,
                        )?,
                        &names,
                        seed,
                    )?;
                    let declared = Declared {
                        score: closure.gradient.gradient.random_effect_treatment.clone(),
                        kind: "monte_carlo_score_outer_product".into(),
                        expectation,
                        chart: closure.hessian.information.chart.clone(),
                        random_effect_treatment: closure
                            .hessian
                            .information
                            .random_effect_treatment
                            .clone(),
                    };
                    (values, declared)
                }
            };
            Ok(ScoreInputs::evaluated(
                ScoreTestInputs {
                    parameters: names,
                    score,
                    subject_scores,
                    information,
                    declaration: declaration(&objective, declared),
                },
                subjects,
                block_evaluations,
            ))
        }
        NullShape::Occasion => {
            let Some((samples, seed)) = samples_and_seed(form) else {
                return Err(refuse(shape, &objective, "observed Hessian, Laplace expected Hessian or first-order information (its closure excludes the log-determinant's curvature)"));
            };
            let closure = crate::population_occasion_laplace_nll_closure(
                model,
                population,
                &capturing,
                &crate::OccasionClosureSettings::default(),
                None,
            )?;
            let names = theta_parameter_names(model);
            let mut collector = BlockEvaluations::default();
            let blocks = closure.block_evaluations();
            collector.record(blocks.clone());
            let failed: Vec<String> = closure
                .conditional_hessian
                .failed_subjects
                .iter()
                .map(|s| s.0.clone())
                .collect();
            let (values, expectation, replicates) = monte_carlo(
                crate::monte_carlo_occasion_score_information(
                    model, population, policy, samples, seed,
                )?,
                &names,
                seed,
            )?;
            if let Some(record) = &replicates {
                collector.merge_report(record);
            }
            let block_evaluations = block_report(
                &collector,
                BlockKind::SubjectWithOccasions,
                subjects,
                &blocks,
                BlockReader::ScoreTest,
            );
            if !failed.is_empty() {
                return Ok(ScoreInputs::failed(subjects, failed, block_evaluations));
            }
            let gradient = &closure.gradient.gradient;
            Ok(ScoreInputs::evaluated(
                ScoreTestInputs {
                    parameters: names,
                    score: gradient.values.iter().map(|g| -g).collect(),
                    subject_scores: closure
                        .gradient
                        .subjects
                        .iter()
                        .map(|s| s.values.iter().map(|g| -g).collect())
                        .collect(),
                    information: values,
                    declaration: declaration(
                        &objective,
                        Declared {
                            score: gradient.random_effect_treatment.clone(),
                            kind: "monte_carlo_score_outer_product".into(),
                            expectation,
                            chart: gradient.chart.clone(),
                            random_effect_treatment: gradient.random_effect_treatment.clone(),
                        },
                    ),
                },
                subjects,
                block_evaluations,
            ))
        }
        NullShape::Group | NullShape::GroupOccasion | NullShape::GroupChain => {
            let Some((samples, seed)) = samples_and_seed(form) else {
                return Err(refuse(shape, &objective, "observed Hessian, Laplace expected Hessian or first-order information (its closure excludes the log-determinant's curvature)"));
            };
            model.reject_any_held(ENTRY)?;
            let (names, gradient, block_scores, blocks, kind, information) = match shape {
                NullShape::Group => {
                    let closure = crate::population_group_laplace_nll_closure(
                        model,
                        population,
                        policy,
                        GROUP_LOGDET_STEP,
                        None,
                    )?;
                    let scores = closure
                        .group_closures
                        .iter()
                        .map(|g| sum_negated(&g.conditional_gradient, &g.logdet_gradient))
                        .collect::<Vec<_>>();
                    (
                        theta_parameter_names(model),
                        closure.gradient.clone(),
                        scores,
                        closure.block_evaluations(),
                        BlockKind::Group,
                        crate::monte_carlo_group_score_information(
                            model, population, policy, samples, seed,
                        )?,
                    )
                }
                NullShape::GroupOccasion => {
                    let closure = crate::population_group_occasion_laplace_nll_closure(
                        model,
                        population,
                        policy,
                        GROUP_LOGDET_STEP,
                        None,
                    )?;
                    let scores = closure
                        .group_closures
                        .iter()
                        .map(|g| sum_negated(&g.conditional_gradient, &g.logdet_gradient))
                        .collect::<Vec<_>>();
                    (
                        theta_parameter_names(model),
                        closure.gradient.clone(),
                        scores,
                        closure.block_evaluations(),
                        BlockKind::GroupWithOccasions,
                        crate::monte_carlo_group_occasion_score_information(
                            model, population, policy, samples, seed,
                        )?,
                    )
                }
                _ => {
                    let closure = crate::population_group_chain_laplace_nll_closure(
                        model,
                        population,
                        policy,
                        GROUP_LOGDET_STEP,
                        None,
                    )?;
                    let scores = closure
                        .unit_closures
                        .iter()
                        .map(|g| sum_negated(&g.conditional_gradient, &g.logdet_gradient))
                        .collect::<Vec<_>>();
                    (
                        crate::group_chain_theta_parameter_names(model),
                        closure.gradient.clone(),
                        scores,
                        closure.block_evaluations(),
                        BlockKind::GroupChainUnit,
                        crate::monte_carlo_group_chain_score_information(
                            model, population, policy, samples, seed,
                        )?,
                    )
                }
            };
            if gradient.len() != names.len() {
                return Err(MantraError::Numerical(format!(
                    "{ENTRY}: the {} closure's gradient has {} coordinates, its labels {}",
                    shape.name(),
                    gradient.len(),
                    names.len()
                )));
            }
            let (values, expectation, replicates) = monte_carlo(information, &names, seed)?;
            let mut collector = BlockEvaluations::default();
            collector.record(blocks.clone());
            if let Some(record) = &replicates {
                collector.merge_report(record);
            }
            let block_evaluations = block_report(
                &collector,
                kind,
                block_scores.len(),
                &blocks,
                BlockReader::ScoreTest,
            );
            Ok(ScoreInputs::evaluated(
                ScoreTestInputs {
                    parameters: names,
                    score: gradient.iter().map(|g| -g).collect(),
                    subject_scores: block_scores,
                    information: values,
                    declaration: declaration(
                        &objective,
                        Declared {
                            score: format!(
                                "the {} joint Laplace objective's gradient: the conditional term \
                                 exact via the envelope theorem, the log-determinant term by \
                                 central finite differences with the mode re-solved (step \
                                 {GROUP_LOGDET_STEP:e}); per-block scores sum over groups",
                                shape.name()
                            ),
                            kind: "monte_carlo_score_outer_product".into(),
                            expectation,
                            chart: "log-positive (fixed effects, residual parameters); \
                                    log-cholesky (Omega, the group covariances)"
                                .into(),
                            random_effect_treatment: format!(
                                "group-hub latent vectors marginalized by the Laplace \
                                 approximation per group, under the {} closure",
                                shape.name()
                            ),
                        },
                    ),
                },
                subjects,
                block_evaluations,
            ))
        }
    }
}

fn sum_negated(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| -(x + y)).collect()
}

/// The single-level `LaplaceContinuous` closure, against any of its information forms.
fn single_level_laplace(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    capturing: &RuntimePolicy,
    form: &ScoreInformationForm,
    cache: Option<&SubjectModeCache>,
) -> Result<ScoreInputs> {
    require_single_level_laplace_closure(model, ENTRY)?;
    let objective = MarginalApproximation::LaplaceContinuous.objective_name();
    let names = theta_parameter_names(model);
    let (gradient, hessian, _sensitivities, unconverged, damped) =
        population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            model, population, capturing, cache,
        )?;
    let mut collector = BlockEvaluations::default();
    let blocks: Vec<BlockEvaluation> = hessian
        .subjects
        .iter()
        .map(|subject| BlockEvaluation {
            block: subject.subject.0.clone(),
            damping: if damped.contains(&subject.subject) {
                subject.damping
            } else {
                0.0
            },
            unconverged: unconverged.contains(&subject.subject),
        })
        .collect();
    collector.record(blocks.clone());
    let subjects = population.subjects.len();
    let block_evaluations = block_report(
        &collector,
        BlockKind::Subject,
        subjects,
        &blocks,
        BlockReader::ScoreTest,
    );
    let failed: Vec<String> = hessian
        .failed_subjects
        .iter()
        .map(|subject| subject.0.clone())
        .collect();
    if !failed.is_empty() {
        return Ok(ScoreInputs::failed(subjects, failed, block_evaluations));
    }
    if gradient.gradient.parameters != names || hessian.information.parameters != names {
        return Err(MantraError::Numerical(format!(
            "{ENTRY}: the closure's coordinates differ from the plan's"
        )));
    }
    let score: Vec<f64> = gradient.gradient.values.iter().map(|g| -g).collect();
    let subject_scores: Vec<Vec<f64>> = gradient
        .subjects
        .iter()
        .map(|subject| subject.values.iter().map(|g| -g).collect())
        .collect();
    let score_treatment = gradient.gradient.random_effect_treatment.clone();
    let mut flagged_information = None;
    let (information, declared) = match form {
        ScoreInformationForm::ObservedHessian => {
            let matrix = &hessian.information;
            (
                matrix.values.clone(),
                Declared {
                    score: score_treatment,
                    kind: kind_name(&matrix.kind),
                    expectation: matrix.expectation.clone(),
                    chart: matrix.chart.clone(),
                    random_effect_treatment: matrix.random_effect_treatment.clone(),
                },
            )
        }
        ScoreInformationForm::LaplaceExpected {
            form,
            draws,
            conditional_hessian_flag_below,
            flagged_draws,
        } => {
            // The score outer product needs only each virtual subject's score: the adjoint path.
            let expected = laplace_expected_information_with_rule(
                model,
                population,
                draws,
                *conditional_hessian_flag_below,
                *flagged_draws,
                policy,
                *form,
            )?;
            if !expected.flagged.is_empty() {
                flagged_information = Some(FlaggedInformation::of(&expected));
            }
            if expected.parameters != names {
                return Err(MantraError::Numerical(format!(
                    "{ENTRY}: the Laplace expected information's coordinates differ from the plan's"
                )));
            }
            let values = expected.values(*form).cloned().ok_or_else(|| {
                let named: Vec<String> = expected
                    .failures
                    .iter()
                    .take(3)
                    .map(|f| {
                        format!(
                            "subject {} draw {}: {}{}",
                            f.subject.0,
                            f.draw,
                            f.status,
                            f.detail
                                .as_deref()
                                .map(|d| format!(" ({d})"))
                                .unwrap_or_default()
                        )
                    })
                    .collect();
                MantraError::Numerical(format!(
                    "{ENTRY}: the Laplace expected information has no total: {} of its virtual \
                     subjects failed: {}",
                    expected.failures.len(),
                    named.join("; ")
                ))
            })?;
            (
                values,
                Declared {
                    score: score_treatment,
                    kind: format!("laplace_expected_{}", form.name()),
                    expectation: expected.expectation.clone(),
                    chart: hessian.information.chart.clone(),
                    random_effect_treatment: expected.random_effect_treatment.clone(),
                },
            )
        }
        ScoreInformationForm::FirstOrderFisherRao { variant } => {
            let first_order =
                first_order_fisher_rao_information(model, population, *variant, policy)?;
            let matrix = &first_order.information;
            if matrix.parameters != names {
                return Err(MantraError::Numerical(format!(
                    "{ENTRY}: the first-order information's coordinates differ from the plan's"
                )));
            }
            (
                matrix.values.clone(),
                Declared {
                    score: score_treatment,
                    kind: kind_name(&matrix.kind),
                    expectation: matrix.expectation.clone(),
                    chart: matrix.chart.clone(),
                    random_effect_treatment: matrix.random_effect_treatment.clone(),
                },
            )
        }
    };
    let mut inputs = ScoreInputs::evaluated(
        ScoreTestInputs {
            parameters: names,
            score,
            subject_scores,
            information,
            declaration: declaration(objective, declared),
        },
        subjects,
        block_evaluations,
    );
    inputs.flagged_information = flagged_information;
    Ok(inputs)
}
