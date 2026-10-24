//! Score (Rao / Lagrange-multiplier) tests at a null point (issue #85).
//!
//! At a point `theta_0 = (psi_0, lambda_hat)` of the population objective — the tested coordinates
//! `psi` at their null value, the nuisance coordinates `lambda` at the fitted null — the score test
//! of `psi = psi_0` needs no step of any optimizer:
//!
//! $$
//! u = s_\psi - B s_\lambda,\quad B = I_{\psi\lambda} I_{\lambda\lambda}^{-1},\quad
//! I_{\mathrm{eff}} = I_{\psi\psi} - B I_{\lambda\psi},\quad T = u^\top I_{\mathrm{eff}}^{-1} u,
//! $$
//!
//! where `s = -grad NLL` is the score of the declared objective and `I` the declared information,
//! both over every free chart coordinate of the plan. `u` is the efficient score: the part of the
//! tested score no nuisance direction explains, so a null that was fitted only to its tolerance
//! (`s_lambda` small but not zero) does not leak its leftover gradient into the statistic. The
//! robust statistic replaces `I_eff` by the variance of the per-subject efficient scores,
//! `V = sum_i u_i u_i^T` (uncentered: under the null their mean is zero), which does not trust the
//! information's model of that variance.
//!
//! What it is, it states: the objective (`LaplaceContinuous`; the closure behind it has no other),
//! the information's kind, expectation, chart and random-effect treatment, the nuisance treatment
//! and the reference distribution, which is the first-order asymptotic chi-square with `k` degrees
//! of freedom. Whether that reference is accurate at a given design is not claimed here (issue
//! #195 owns critical values). Nothing here fits: the null point is the caller's, and a caller
//! that has not fitted the nuisance coordinates gets the efficient score at the point it gave.
//!
//! The pure core ([`score_test_from`]) takes any score and information over the same labelled
//! coordinates; [`laplace_score_test`] evaluates them from the exact single-level Laplace closure.

use crate::efficient_information::{efficient_information, EfficientInformation};
use crate::first_order_marginal::{
    first_order_fisher_rao_information, FirstOrderInformationVariant,
};
use crate::laplace_expected::{
    laplace_expected_information, laplace_expected_score_information, LaplaceDraws,
    LaplaceInformationForm,
};
use crate::population_conditional_nll_closure::{
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    require_single_level_laplace_closure, theta_parameter_names,
};
use crate::{
    BlockEvaluation, BlockEvaluationReport, BlockEvaluations, BlockKind, BlockReader,
    InformationKind,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectModeCache;
use mantra_model::{
    chi_square, ExecutableModelPlan, LogDetHessianModel, RuntimePolicy, UnidentifiableEtaPolicy,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The population objective every score test here is a test under.
pub const SCORE_TEST_OBJECTIVE: &str = "LaplaceContinuous";

/// The reference distribution the p-values are read from.
pub const SCORE_TEST_REFERENCE_DISTRIBUTION: &str = "chi_square_first_order_asymptotic";

/// How the nuisance coordinates are treated.
pub const SCORE_TEST_NUISANCE_TREATMENT: &str = "efficient score and Schur complement of the \
    declared information against every free coordinate of the plan that is not tested";

const ENTRY: &str = "score_test";

/// Which coordinates are tested; every other free coordinate of the plan is a nuisance coordinate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreTestPartition {
    /// Chart coordinate labels, as the closure names them (`theta_parameter_names`).
    pub tested: Vec<String>,
    /// Coordinates that are neither tested nor nuisance: dropped from the score and the
    /// information before the partition is made. Exact for coordinates that sit at a value where
    /// they leave the model unchanged (another candidate's coefficients at zero, when several
    /// candidates share one evaluation): the derivatives in every other coordinate are then the
    /// model's without them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<String>,
}

impl ScoreTestPartition {
    pub fn tested(tested: Vec<String>) -> Self {
        Self {
            tested,
            excluded: Vec::new(),
        }
    }
}

/// The information a score test's statistic is read against. The score is always the exact
/// observed score of the objective at the null point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScoreInformationForm {
    /// The exact observed Hessian of the Laplace objective at the null point, from the same
    /// closure as the score.
    ObservedLaplaceHessian,
    /// The Laplace expected information of the population's design, by Monte Carlo over virtual
    /// subjects simulated at the null point (`laplace_expected_information`; the score outer
    /// product alone through `laplace_expected_score_information`).
    LaplaceExpected {
        form: LaplaceInformationForm,
        draws: LaplaceDraws,
        /// A virtual subject whose prior-whitened conditional Hessian is below this is a failed
        /// draw (issue #271's audit).
        conditional_hessian_flag_below: f64,
    },
    /// The first-order Fisher-Rao information of the population's design at the null point.
    FirstOrderFisherRao {
        variant: FirstOrderInformationVariant,
    },
}

/// What a score test is a test of, stated beside its numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreTestDeclaration {
    pub objective: String,
    pub score: String,
    pub information_kind: String,
    pub information_expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub nuisance_treatment: String,
    pub reference_distribution: String,
}

/// A score and an information over the same labelled coordinates, with the per-subject scores the
/// robust statistic needs.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreTestInputs {
    pub parameters: Vec<String>,
    /// `-grad NLL` at the null point.
    pub score: Vec<f64>,
    /// Each subject's `-grad NLL_i`, in population order.
    pub subject_scores: Vec<Vec<f64>>,
    pub information: Vec<Vec<f64>>,
    pub declaration: ScoreTestDeclaration,
}

/// The robust (sandwich) score statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RobustScoreStatistic {
    /// `u^T V^-1 u`; absent where `V` does not factor.
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub ln_p_value: Option<f64>,
    /// `V = sum_i u_i u_i^T`, uncentered.
    pub covariance: Vec<Vec<f64>>,
    /// Subjects whose efficient scores make up `V`.
    pub subjects: usize,
    /// Why there is no statistic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<String>,
}

/// One score test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreTestResult {
    pub declaration: ScoreTestDeclaration,
    pub tested: Vec<String>,
    pub nuisance: Vec<String>,
    /// `s_psi`, the tested block of the score as evaluated.
    pub score: Vec<f64>,
    /// `u = s_psi - B s_lambda`.
    pub efficient_score: Vec<f64>,
    /// `I_eff = I_psi,psi - B I_lambda,psi`.
    pub efficient_information: Vec<Vec<f64>>,
    pub degrees_of_freedom: usize,
    /// `u^T I_eff^-1 u`; absent where `I_eff` does not factor.
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub ln_p_value: Option<f64>,
    /// `I_eff^-1 u`: the first Newton step of the tested coordinates from the null, with the
    /// nuisance coordinates profiled to first order.
    pub one_step_estimate: Option<Vec<f64>>,
    /// `s_lambda^T I_lambda,lambda^-1 s_lambda`: how far the null point is from stationarity in
    /// the nuisance coordinates, in the information's own units (zero at an exactly fitted null).
    pub nuisance_stationarity: f64,
    /// Why there is no statistic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<String>,
    pub robust: RobustScoreStatistic,
}

fn quadratic_form_through_factor(matrix: &[Vec<f64>], vector: &[f64]) -> Result<(f64, Vec<f64>)> {
    let factor = mantra_model::cholesky(matrix)?;
    let solution = mantra_engine::solve_cholesky(&factor, vector)?;
    let value = vector.iter().zip(&solution).map(|(a, b)| a * b).sum();
    Ok((value, solution))
}

fn tested_indices(parameters: &[String], partition: &ScoreTestPartition) -> Result<Vec<usize>> {
    if partition.tested.is_empty() {
        return Err(MantraError::Validation(
            "a score test needs at least one tested coordinate".into(),
        ));
    }
    partition
        .tested
        .iter()
        .map(|label| {
            parameters.iter().position(|p| p == label).ok_or_else(|| {
                MantraError::Validation(format!(
                    "tested coordinate `{label}` is not a free coordinate of the plan ({}); a \
                     held parameter has no coordinate and cannot be tested",
                    parameters.join(", ")
                ))
            })
        })
        .collect()
}

/// `inputs` with the coordinates `excluded` dropped.
fn without(inputs: &ScoreTestInputs, excluded: &[String]) -> Result<ScoreTestInputs> {
    for label in excluded {
        if !inputs.parameters.contains(label) {
            return Err(MantraError::Validation(format!(
                "excluded coordinate `{label}` is not a coordinate of the score"
            )));
        }
    }
    let kept: Vec<usize> = (0..inputs.parameters.len())
        .filter(|&i| !excluded.contains(&inputs.parameters[i]))
        .collect();
    let pick = |vector: &[f64]| kept.iter().map(|&i| vector[i]).collect::<Vec<f64>>();
    Ok(ScoreTestInputs {
        parameters: kept.iter().map(|&i| inputs.parameters[i].clone()).collect(),
        score: pick(&inputs.score),
        subject_scores: inputs.subject_scores.iter().map(|s| pick(s)).collect(),
        information: kept.iter().map(|&i| pick(&inputs.information[i])).collect(),
        declaration: inputs.declaration.clone(),
    })
}

/// The statistic, p-value and its logarithm of `quadratic` with `df` degrees of freedom.
fn tail(statistic: f64, df: usize) -> (Option<f64>, Option<f64>) {
    (
        Some(chi_square::sf(statistic, df)),
        Some(chi_square::ln_sf(statistic, df)),
    )
}

/// The score test of `partition` from a score and an information over the same coordinates.
pub fn score_test_from(
    inputs: &ScoreTestInputs,
    partition: &ScoreTestPartition,
) -> Result<ScoreTestResult> {
    let dimension = inputs.parameters.len();
    if inputs.score.len() != dimension
        || inputs.information.len() != dimension
        || inputs
            .subject_scores
            .iter()
            .any(|subject| subject.len() != dimension)
    {
        return Err(MantraError::Validation(format!(
            "a score test over {dimension} coordinates was given a score of length {} and an \
             information of size {}",
            inputs.score.len(),
            inputs.information.len()
        )));
    }
    if inputs.score.iter().any(|v| !v.is_finite())
        || inputs
            .information
            .iter()
            .any(|row| row.iter().any(|v| !v.is_finite()))
    {
        return Err(MantraError::Numerical(
            "the score or the information at the null point is not finite".into(),
        ));
    }
    let restricted;
    let inputs = if partition.excluded.is_empty() {
        inputs
    } else {
        restricted = without(inputs, &partition.excluded)?;
        &restricted
    };
    let tested = tested_indices(&inputs.parameters, partition)?;
    let partitioned: EfficientInformation = efficient_information(&inputs.information, &tested)?;
    let efficient_score = partitioned.project(&inputs.score);
    let nuisance_score: Vec<f64> = partitioned
        .nuisance
        .iter()
        .map(|&n| inputs.score[n])
        .collect();
    let nuisance_stationarity = if partitioned.nuisance.is_empty() {
        0.0
    } else {
        let block: Vec<Vec<f64>> = partitioned
            .nuisance
            .iter()
            .map(|&i| {
                partitioned
                    .nuisance
                    .iter()
                    .map(|&j| 0.5 * (inputs.information[i][j] + inputs.information[j][i]))
                    .collect()
            })
            .collect();
        quadratic_form_through_factor(&block, &nuisance_score)?.0
    };
    let df = tested.len();
    let (statistic, one_step_estimate, withheld) =
        match quadratic_form_through_factor(&partitioned.schur, &efficient_score) {
            Ok((value, step)) => (Some(value), Some(step), None),
            Err(_) => (
                None,
                None,
                Some(
                    "the efficient information of the tested coordinates is not numerically \
                     positive definite: the data carry no information on some combination of \
                     them once the nuisance coordinates are profiled"
                        .to_string(),
                ),
            ),
        };
    let (p_value, ln_p_value) = match statistic {
        Some(value) => tail(value, df),
        None => (None, None),
    };

    let subject_efficient: Vec<Vec<f64>> = inputs
        .subject_scores
        .iter()
        .map(|score| partitioned.project(score))
        .collect();
    let mut covariance = vec![vec![0.0; df]; df];
    for u in &subject_efficient {
        for (a, row) in covariance.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                *value += u[a] * u[c];
            }
        }
    }
    let robust = if subject_efficient.len() < df {
        RobustScoreStatistic {
            statistic: None,
            p_value: None,
            ln_p_value: None,
            covariance,
            subjects: subject_efficient.len(),
            withheld: Some(format!(
                "{} subject scores cannot estimate the variance of {df} efficient scores",
                subject_efficient.len()
            )),
        }
    } else {
        match quadratic_form_through_factor(&covariance, &efficient_score) {
            Ok((value, _)) => {
                let (p_value, ln_p_value) = tail(value, df);
                RobustScoreStatistic {
                    statistic: Some(value),
                    p_value,
                    ln_p_value,
                    covariance,
                    subjects: subject_efficient.len(),
                    withheld: None,
                }
            }
            Err(_) => RobustScoreStatistic {
                statistic: None,
                p_value: None,
                ln_p_value: None,
                covariance,
                subjects: subject_efficient.len(),
                withheld: Some(
                    "the variance of the subjects' efficient scores is not numerically positive \
                     definite"
                        .into(),
                ),
            },
        }
    };

    let name = |indices: &[usize]| -> Vec<String> {
        indices
            .iter()
            .map(|&i| inputs.parameters[i].clone())
            .collect()
    };
    Ok(ScoreTestResult {
        declaration: inputs.declaration.clone(),
        tested: name(&tested),
        nuisance: name(&partitioned.nuisance),
        score: tested.iter().map(|&t| inputs.score[t]).collect(),
        efficient_score,
        efficient_information: partitioned.schur,
        degrees_of_freedom: df,
        statistic,
        p_value,
        ln_p_value,
        one_step_estimate,
        nuisance_stationarity,
        withheld,
        robust,
    })
}

/// A Laplace score test as evaluated: its result, or the subjects that kept it from having one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceScoreTestEvaluation {
    /// Absent while any subject failed: a statistic is never summed over the survivors.
    pub result: Option<ScoreTestResult>,
    pub subjects: usize,
    /// Subjects whose evaluation at the null point failed, by name.
    pub failed_subjects: Vec<String>,
    /// What the evaluation said of its Laplace blocks (issue #283): absent where every mode search
    /// converged and every factor was the Hessian's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<BlockEvaluationReport>,
}

fn kind_name(kind: &InformationKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| match value {
            serde_json::Value::String(name) => Some(name),
            other => other
                .as_object()
                .and_then(|o| o.keys().next().cloned())
                .map(|key| key.to_string()),
        })
        .unwrap_or_else(|| format!("{kind:?}"))
}

/// The score and information of the plan's every free coordinate at its own parameter values,
/// under the exact single-level `LaplaceContinuous` closure: one evaluation that any number of
/// partitions read (`score_test_from`). Subject failures are captured and named (the policy's
/// capture setting is overridden for this evaluation): while there is one, there are no inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplaceScoreInputs {
    /// Absent while any subject failed.
    pub inputs: Option<ScoreTestInputs>,
    pub subjects: usize,
    pub failed_subjects: Vec<String>,
    pub block_evaluations: Option<BlockEvaluationReport>,
}

impl LaplaceScoreInputs {
    /// The score test of `partition` from these inputs.
    pub fn test(&self, partition: &ScoreTestPartition) -> Result<LaplaceScoreTestEvaluation> {
        Ok(LaplaceScoreTestEvaluation {
            result: match &self.inputs {
                Some(inputs) => Some(score_test_from(inputs, partition)?),
                None => None,
            },
            subjects: self.subjects,
            failed_subjects: self.failed_subjects.clone(),
            block_evaluations: self.block_evaluations.clone(),
        })
    }
}

/// See [`LaplaceScoreInputs`].
pub fn laplace_score_inputs(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    form: &ScoreInformationForm,
    cache: Option<&SubjectModeCache>,
) -> Result<LaplaceScoreInputs> {
    require_single_level_laplace_closure(model, ENTRY)?;
    if policy.logdet_hessian != LogDetHessianModel::Exact {
        return Err(MantraError::Validation(format!(
            "{ENTRY}: the runtime policy excludes the Laplace log-determinant's Hessian \
             (`logdet_hessian: excluded`), so the closure's curvature is not the observed \
             information of {SCORE_TEST_OBJECTIVE}; rerun with the exact log-determinant Hessian"
        )));
    }
    if policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore {
        return Err(MantraError::Validation(format!(
            "{ENTRY}: an unidentifiable-eta policy other than `ignore` projects random effects \
             away from their conditional modes, so the closure's score is not the score of \
             {SCORE_TEST_OBJECTIVE}"
        )));
    }
    let names = theta_parameter_names(model);
    let mut capturing = policy.clone();
    capturing.capture_subject_failures = true;
    let (gradient, hessian, _sensitivities, unconverged, damped) =
        population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            model, population, &capturing, cache,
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
    let block_evaluations = crate::block_evaluations::report(
        &collector,
        BlockKind::Subject,
        population.subjects.len(),
        &blocks,
        BlockReader::ScoreTest,
    );
    let failed_subjects: Vec<String> = hessian
        .failed_subjects
        .iter()
        .map(|subject| subject.0.clone())
        .collect();
    let subjects = population.subjects.len();
    if !failed_subjects.is_empty() {
        return Ok(LaplaceScoreInputs {
            inputs: None,
            subjects,
            failed_subjects,
            block_evaluations,
        });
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
    let declare = |information_kind: String,
                   expectation: String,
                   chart: String,
                   random_effect_treatment: String| ScoreTestDeclaration {
        objective: SCORE_TEST_OBJECTIVE.into(),
        score: gradient.gradient.random_effect_treatment.clone(),
        information_kind,
        information_expectation: expectation,
        chart,
        random_effect_treatment,
        nuisance_treatment: SCORE_TEST_NUISANCE_TREATMENT.into(),
        reference_distribution: SCORE_TEST_REFERENCE_DISTRIBUTION.into(),
    };
    let (information, declaration) = match form {
        ScoreInformationForm::ObservedLaplaceHessian => {
            let matrix = &hessian.information;
            (
                matrix.values.clone(),
                declare(
                    kind_name(&matrix.kind),
                    matrix.expectation.clone(),
                    matrix.chart.clone(),
                    matrix.random_effect_treatment.clone(),
                ),
            )
        }
        ScoreInformationForm::LaplaceExpected {
            form,
            draws,
            conditional_hessian_flag_below,
        } => {
            // The score outer product needs only each virtual subject's score: the adjoint path.
            let operator = match form {
                LaplaceInformationForm::ScoreOuterProduct => laplace_expected_score_information,
                LaplaceInformationForm::ExpectedObservedHessian => laplace_expected_information,
            };
            let expected = operator(
                model,
                population,
                draws,
                *conditional_hessian_flag_below,
                policy,
            )?;
            if expected.parameters != names {
                return Err(MantraError::Numerical(format!(
                    "{ENTRY}: the Laplace expected information's coordinates differ from the plan's"
                )));
            }
            let values = expected.values(*form).cloned().ok_or_else(|| {
                MantraError::Numerical(format!(
                    "{ENTRY}: the Laplace expected information has no total: {} of its virtual \
                     subjects failed",
                    expected.failures.len()
                ))
            })?;
            (
                values,
                declare(
                    format!("laplace_expected_{}", form.name()),
                    expected.expectation.clone(),
                    hessian.information.chart.clone(),
                    expected.random_effect_treatment.clone(),
                ),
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
                declare(
                    kind_name(&matrix.kind),
                    matrix.expectation.clone(),
                    matrix.chart.clone(),
                    matrix.random_effect_treatment.clone(),
                ),
            )
        }
    };
    Ok(LaplaceScoreInputs {
        inputs: Some(ScoreTestInputs {
            parameters: names,
            score,
            subject_scores,
            information,
            declaration,
        }),
        subjects,
        failed_subjects,
        block_evaluations,
    })
}

/// The score test of `partition` at the plan's own parameter values (see
/// [`laplace_score_inputs`]).
pub fn laplace_score_test(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    partition: &ScoreTestPartition,
    form: &ScoreInformationForm,
    cache: Option<&SubjectModeCache>,
) -> Result<LaplaceScoreTestEvaluation> {
    // Fail fast on a plan outside the closure, then on an unknown label, before any subject is
    // evaluated.
    require_single_level_laplace_closure(model, ENTRY)?;
    let names = theta_parameter_names(model);
    tested_indices(&names, partition)?;
    laplace_score_inputs(model, population, policy, form, cache)?.test(partition)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration() -> ScoreTestDeclaration {
        ScoreTestDeclaration {
            objective: SCORE_TEST_OBJECTIVE.into(),
            score: "test".into(),
            information_kind: "test".into(),
            information_expectation: "test".into(),
            chart: "test".into(),
            random_effect_treatment: "test".into(),
            nuisance_treatment: SCORE_TEST_NUISANCE_TREATMENT.into(),
            reference_distribution: SCORE_TEST_REFERENCE_DISTRIBUTION.into(),
        }
    }

    fn inputs() -> ScoreTestInputs {
        let subject_scores = vec![
            vec![0.4, -0.2, 0.3, 0.1],
            vec![-0.1, 0.5, 0.2, -0.3],
            vec![0.3, 0.1, -0.4, 0.2],
            vec![0.2, 0.3, 0.1, 0.4],
            vec![-0.2, -0.1, 0.3, 0.1],
        ];
        let score = (0..4)
            .map(|k| subject_scores.iter().map(|s| s[k]).sum())
            .collect();
        ScoreTestInputs {
            parameters: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            score,
            subject_scores,
            information: vec![
                vec![4.0, 1.0, 0.5, 0.2],
                vec![1.0, 3.0, 0.2, 0.1],
                vec![0.5, 0.2, 2.0, 0.3],
                vec![0.2, 0.1, 0.3, 1.5],
            ],
            declaration: declaration(),
        }
    }

    #[test]
    fn an_excluded_coordinate_is_dropped_before_the_partition() {
        let full = inputs();
        let excluded = ScoreTestPartition {
            tested: vec!["c".into()],
            excluded: vec!["d".into()],
        };
        let dropped = without(&full, &["d".to_string()]).unwrap();
        let by_hand =
            score_test_from(&dropped, &ScoreTestPartition::tested(vec!["c".into()])).unwrap();
        let by_partition = score_test_from(&full, &excluded).unwrap();
        assert_eq!(by_hand, by_partition);
        assert_eq!(
            by_partition.nuisance,
            vec!["a".to_string(), "b".to_string()]
        );
        // With `d` as nuisance instead, the statistic differs.
        let with_d = score_test_from(&full, &ScoreTestPartition::tested(vec!["c".into()])).unwrap();
        assert_ne!(with_d.statistic, by_partition.statistic);
    }

    #[test]
    fn the_robust_statistic_is_bounded_by_the_subject_count_and_sums_to_the_efficient_score() {
        let full = inputs();
        let result = score_test_from(
            &full,
            &ScoreTestPartition::tested(vec!["c".into(), "d".into()]),
        )
        .unwrap();
        let partitioned = efficient_information(&full.information, &[2, 3]).unwrap();
        let summed: Vec<f64> = (0..2)
            .map(|k| {
                full.subject_scores
                    .iter()
                    .map(|s| partitioned.project(s)[k])
                    .sum()
            })
            .collect();
        for (a, b) in summed.iter().zip(&result.efficient_score) {
            assert!((a - b).abs() < 1e-12);
        }
        let robust = result.robust.statistic.unwrap();
        assert!(robust <= full.subject_scores.len() as f64 + 1e-12);
        assert_eq!(result.degrees_of_freedom, 2);
        let t = result.statistic.unwrap();
        assert!((result.p_value.unwrap() - chi_square::sf(t, 2)).abs() < 1e-15);
    }

    #[test]
    fn a_statistic_with_no_information_is_withheld_not_ridged() {
        let mut flat = inputs();
        // `c` and `d` identical in the information: no information on their difference.
        for row in flat.information.iter_mut() {
            row[3] = row[2];
        }
        flat.information[3] = flat.information[2].clone();
        let result = score_test_from(
            &flat,
            &ScoreTestPartition::tested(vec!["c".into(), "d".into()]),
        )
        .unwrap();
        assert!(result.statistic.is_none() && result.p_value.is_none());
        assert!(result
            .withheld
            .unwrap()
            .contains("not numerically positive definite"));
        let error = score_test_from(&flat, &ScoreTestPartition::tested(vec!["zz".into()]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("zz"), "{error}");
    }
}
