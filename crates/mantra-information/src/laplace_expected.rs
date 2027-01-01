//! The expected information of the Laplace objective, by Monte Carlo over virtual subjects with
//! record-keyed draws (issue #49).
//!
//! For each template subject `s` of a design, `R` virtual subjects are simulated from the model: the
//! `r`-th draws its random effects on the `random_effects` stream of replicate `r` and each record's
//! residual on that record's own stream (`mantra_engine::simulate::simulate_subject_stochastic_record_keyed`),
//! so a record keeps its draw whatever time a design moves it to and whatever other records the design
//! gives the subject: candidates of one design search share their draws (common random numbers), and the
//! criterion is a sample-average approximation, smooth in the observation times.
//!
//! Each virtual subject is scored by the exact implicit-function-theorem closure of `laplace_nll`
//! (the objective a fit minimizes), giving its score `s` and observed Hessian `H` over
//! `theta = [fixed; residual; omega_log_cholesky]`. Per template subject the operator returns
//!
//! ```text
//! S_s = (1/R) sum_r s s^T   (the score outer product)
//! H_s = (1/R) sum_r H       (the expected observed Hessian)
//! ```
//!
//! and their sums over the template subjects, with entry-wise Monte Carlo standard errors and the mean
//! score (zero in expectation for an exact likelihood; for the Laplace approximation it is a
//! diagnostic of the approximation, not of the draws). The two forms are different quantities because
//! the Laplace objective is an approximation of the marginal likelihood; neither is reported as the
//! other.
//!
//! A virtual subject whose evaluation failed, whose conditional-mode search stopped short, or whose
//! conditional Hessian is nearly singular against its prior is listed by name; it is never dropped
//! from an average. The last is issue #271's audit, the smallest eigenvalue of the prior-whitened
//! conditional Hessian at the mode, below a declared threshold: there the mode is near a fold, the
//! Laplace term's log-determinant falls without bound while the marginal stays bounded, and one such
//! draw's score can dominate the average. A design search over a sample-average criterion finds
//! designs that put a draw there (issue #49, `validation/design_simest`), so the draw fails. A template subject with any such draw has no
//! expected information here (`subjects[i].score` is `None`), and the totals are `None` while any
//! template subject has none: the caller decides what a candidate with a failed draw is.
//!
//! That is the default rule for a flagged draw ([`FlaggedDraws::Fail`]). On a large population a
//! reader not searching over the draws meets a flagged one by chance alone (issue #366: one of
//! 12,740 virtual subjects at eigenvalue 0.268 voided a covariate screen), so a reader may declare
//! [`FlaggedDraws::Counted`] instead: a flagged draw whose conditional Hessian has a factor keeps its
//! score in the average and is listed in `flagged`, and the totals are qualified only while the
//! flagged draws supply at most a declared share of the score outer product in every direction,
//! `lambda_max(T^-1 F)` with `T` the total and `F` the flagged draws' part of it (`F <= T`, so the
//! share is in `[0, 1]`). The share, never the count, is the test: one draw near a fold can carry
//! almost all of a total. A draw with no Laplace term, or that could not be audited, still fails.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic_record_keyed, SimulationConfig};
use mantra_engine::PredictionRecordState;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::population_conditional_nll_closure::{
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    theta_parameter_names,
};
use crate::zero_matrix;

/// Which expected information of the Laplace objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LaplaceInformationForm {
    /// `E[s s^T]`, `s` the exact Laplace score of a virtual subject.
    ScoreOuterProduct,
    /// `E[H]`, `H` the exact observed Laplace Hessian of a virtual subject.
    ExpectedObservedHessian,
}

impl LaplaceInformationForm {
    pub fn name(self) -> &'static str {
        match self {
            Self::ScoreOuterProduct => "score_outer_product",
            Self::ExpectedObservedHessian => "expected_observed_hessian",
        }
    }
}

/// The virtual subjects behind a Laplace expected information.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceDraws {
    /// Virtual subjects per template subject (`R`).
    pub virtual_subjects: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
}

/// What a virtual subject the conditional-Hessian audit flags is (issue #366; see the module doc).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum FlaggedDraws {
    /// A failed draw: no total while there is one (issue #49's rule, a design search's).
    #[default]
    Fail,
    /// Kept in the average and listed; the totals are qualified only while the flagged draws'
    /// share of the score outer product, in every direction, is at most `max_information_share`.
    Counted { max_information_share: f64 },
}

impl FlaggedDraws {
    pub fn is_fail(&self) -> bool {
        matches!(self, Self::Fail)
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Fail => Ok(()),
            Self::Counted {
                max_information_share,
            } if max_information_share.is_finite()
                && (0.0..1.0).contains(max_information_share) =>
            {
                Ok(())
            }
            Self::Counted {
                max_information_share,
            } => Err(MantraError::Validation(format!(
                "a counted flagged draw's max_information_share must be in [0, 1), not \
                 {max_information_share}"
            ))),
        }
    }
}

/// A virtual subject that has no score and Hessian in the average, or (in `flagged`) one the audit
/// flagged and the declared rule kept in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceDrawFailure {
    pub subject: SubjectId,
    /// The virtual subject's index `r`.
    pub draw: usize,
    /// `simulation_failed`, `evaluation_failed`, `mode_search_stopped_short` or
    /// `nearly_singular_conditional_hessian`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// One template subject's Laplace expected information.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceSubjectInformation {
    pub subject: SubjectId,
    /// `(1/R) sum_r s s^T`; `None` when any of its draws failed.
    pub score: Option<Vec<Vec<f64>>>,
    /// `(1/R) sum_r H`; `None` when any of its draws failed.
    pub hessian: Option<Vec<Vec<f64>>>,
}

/// The Laplace expected information of a design (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceExpectedInformation {
    pub parameters: Vec<String>,
    pub draws: LaplaceDraws,
    /// Sum over template subjects of their score outer products; `None` while any draw failed.
    pub score: Option<Vec<Vec<f64>>>,
    /// Sum over template subjects of their expected observed Hessians; `None` while any draw failed,
    /// and when only the score outer product was computed (`laplace_expected_score_information`).
    pub hessian: Option<Vec<Vec<f64>>>,
    /// Entry-wise Monte Carlo standard error of `score` (`None` with it).
    pub score_standard_error: Option<Vec<Vec<f64>>>,
    /// Entry-wise Monte Carlo standard error of `hessian` (`None` with it).
    pub hessian_standard_error: Option<Vec<Vec<f64>>>,
    /// Sum over template subjects of the mean score (`None` with the totals), and its standard error.
    pub mean_score: Option<Vec<f64>>,
    pub mean_score_standard_error: Option<Vec<f64>>,
    pub subjects: Vec<LaplaceSubjectInformation>,
    /// Every virtual subject with no score and Hessian in the average, in template and draw order.
    pub failures: Vec<LaplaceDrawFailure>,
    /// A draw whose prior-whitened conditional Hessian has its smallest eigenvalue below this is a
    /// failed draw (`nearly_singular_conditional_hessian`): its mode is near a fold, where the Laplace
    /// term and its derivatives are not the marginal's (issue #271's audit; `0` audits nothing).
    pub conditional_hessian_flag_below: f64,
    /// The smallest prior-whitened eigenvalue over the audited draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_prior_whitened_eigenvalue: Option<f64>,
    /// How a flagged draw is read (issue #366); absent, it is a failed draw.
    #[serde(default, skip_serializing_if = "FlaggedDraws::is_fail")]
    pub flagged_draws: FlaggedDraws,
    /// The flagged virtual subjects `Counted` kept in the average, in template and draw order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flagged: Vec<LaplaceDrawFailure>,
    /// `lambda_max(T^-1 F)`: the largest share of the score outer product, in any direction, that
    /// the flagged draws supply (present with a total and a flagged draw).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flagged_information_share: Option<f64>,
    /// Why the totals, which are present, are not qualified; empty where they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
    /// What the information is, stated beside its values.
    pub expectation: String,
    pub random_effect_treatment: String,
}

impl LaplaceExpectedInformation {
    /// The total of `form`, `None` while any draw failed.
    pub fn values(&self, form: LaplaceInformationForm) -> Option<&Vec<Vec<f64>>> {
        match form {
            LaplaceInformationForm::ScoreOuterProduct => self.score.as_ref(),
            LaplaceInformationForm::ExpectedObservedHessian => self.hessian.as_ref(),
        }
    }

    /// The Monte Carlo standard error of `form`'s total, entry-wise.
    pub fn standard_error(&self, form: LaplaceInformationForm) -> Option<&Vec<Vec<f64>>> {
        match form {
            LaplaceInformationForm::ScoreOuterProduct => self.score_standard_error.as_ref(),
            LaplaceInformationForm::ExpectedObservedHessian => self.hessian_standard_error.as_ref(),
        }
    }
}

/// The name a virtual subject is scored under: unique across a design's template subjects.
fn virtual_id(subject: &SubjectId, draw: usize) -> SubjectId {
    SubjectId(format!("{}#v{draw}", subject.0))
}

/// `subject` with each observed or censored record's value replaced by its simulated one.
fn virtual_subject(
    model: &ExecutableModelPlan,
    template: &SubjectEvents,
    draw: usize,
    records: &[mantra_engine::simulate::SimulatedRecord],
) -> Result<SubjectEvents> {
    let mut events = Vec::with_capacity(template.events.len());
    for record in &template.events {
        let mut record = record.clone();
        if matches!(
            record.event,
            EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
        ) {
            let simulated = records
                .iter()
                .find(|r| mantra_engine::is_simulated_record_of(model, &record, r))
                .ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "no simulated value for row {} of {}",
                        record.source_row, template.subject.0
                    ))
                })?;
            record.event = match (simulated.record_state, simulated.simulated_observation) {
                (PredictionRecordState::Observed, Some(value)) => EventKind::Observation { value },
                (PredictionRecordState::Censored, Some(_)) => {
                    let direction = simulated.censoring().direction().ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "row {} of {} was simulated censored without a limit",
                            record.source_row, template.subject.0
                        ))
                    })?;
                    EventKind::CensoredObservation {
                        direction,
                        lloq: simulated.lloq,
                        uloq: simulated.uloq,
                    }
                }
                (state, _) => {
                    return Err(MantraError::Numerical(format!(
                        "row {} of {} was simulated {state:?}",
                        record.source_row, template.subject.0
                    )))
                }
            };
        }
        record.subject = virtual_id(&template.subject, draw);
        events.push(record);
    }
    Ok(SubjectEvents {
        subject: virtual_id(&template.subject, draw),
        events,
    })
}

fn outer(s: &[f64]) -> Vec<Vec<f64>> {
    s.iter()
        .map(|a| s.iter().map(|b| a * b).collect())
        .collect()
}

/// Mean and entry-wise standard error of the mean of `samples` (all the same shape).
fn mean_and_error(samples: &[Vec<Vec<f64>>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = samples.len() as f64;
    let d = samples[0].len();
    let mut mean = zero_matrix(d);
    let mut error = zero_matrix(d);
    for a in 0..d {
        for b in 0..d {
            let m = samples.iter().map(|x| x[a][b]).sum::<f64>() / n;
            mean[a][b] = m;
            if samples.len() > 1 {
                let v = samples.iter().map(|x| (x[a][b] - m).powi(2)).sum::<f64>() / (n - 1.0);
                error[a][b] = (v / n).sqrt();
            }
        }
    }
    (mean, error)
}

/// The Laplace expected information of `template`'s design (see the module doc): both forms.
pub fn laplace_expected_information(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    policy: &RuntimePolicy,
) -> Result<LaplaceExpectedInformation> {
    expected_information(
        model,
        template,
        draws,
        conditional_hessian_flag_below,
        FlaggedDraws::Fail,
        policy,
        true,
        None,
    )
    .map(|(information, _)| information)
}

/// The score outer product `E[s s^T]` alone (issue #85): each virtual subject's exact score from
/// the implicit adjoint gradient, one adjoint solve per subject, with no observed Hessian and so
/// none of the fourth-order jets the full closure needs. The same virtual subjects, failures and
/// audit as [`laplace_expected_information`]; `hessian` and its standard error are absent.
pub fn laplace_expected_score_information(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    policy: &RuntimePolicy,
) -> Result<LaplaceExpectedInformation> {
    expected_information(
        model,
        template,
        draws,
        conditional_hessian_flag_below,
        FlaggedDraws::Fail,
        policy,
        false,
        None,
    )
    .map(|(information, _)| information)
}

/// The Laplace expected information of `form` under a declared rule for flagged draws (issue #366):
/// the one computation behind [`laplace_expected_information`] (both forms, read as `form`) and
/// [`laplace_expected_score_information`], which use [`FlaggedDraws::Fail`].
pub fn laplace_expected_information_with_rule(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    flagged_draws: FlaggedDraws,
    policy: &RuntimePolicy,
    form: LaplaceInformationForm,
) -> Result<LaplaceExpectedInformation> {
    expected_information(
        model,
        template,
        draws,
        conditional_hessian_flag_below,
        flagged_draws,
        policy,
        matches!(form, LaplaceInformationForm::ExpectedObservedHessian),
        None,
    )
    .map(|(information, _)| information)
}

/// The same expectation with each virtual subject's marginal likelihood, score and observed Hessian
/// taken by adaptive Gauss-Hermite quadrature (`nodes_per_dimension` nodes an effect, issue #51),
/// where `None` is the Laplace closure. Records below a limit leave a subject's random effects with
/// a one-sided law, whose Laplace score can have a mean far from zero; its outer product then
/// overstates the information, by any amount a design search can find.
#[allow(clippy::too_many_arguments)]
pub fn expected_information_by_quadrature(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    flagged_draws: FlaggedDraws,
    policy: &RuntimePolicy,
    form: LaplaceInformationForm,
    nodes_per_dimension: Option<usize>,
) -> Result<LaplaceExpectedInformation> {
    if nodes_per_dimension.is_some_and(|nodes| nodes < 2) {
        return Err(MantraError::Validation(
            "quadrature_nodes must be at least 2; without it the scores are the Laplace \
             approximation's"
                .into(),
        ));
    }
    expected_information(
        model,
        template,
        draws,
        conditional_hessian_flag_below,
        flagged_draws,
        policy,
        matches!(form, LaplaceInformationForm::ExpectedObservedHessian),
        nodes_per_dimension,
    )
    .map(|(information, _)| information)
}

/// [`laplace_expected_score_information`] with each virtual subject's score, grouped by template
/// subject (issue #216): `scores[s][r]` is the `r`-th virtual subject of the `s`-th template
/// subject whose draws all succeeded, in template order. The total is `sum_s mean_r s s^T`, so a
/// direction's Monte Carlo error is the sum over template subjects of each one's own, never a
/// pooled variance across them (which would count their differences as noise).
pub fn laplace_expected_score_information_with_scores(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    policy: &RuntimePolicy,
) -> Result<(LaplaceExpectedInformation, Vec<Vec<Vec<f64>>>)> {
    expected_information(
        model,
        template,
        draws,
        conditional_hessian_flag_below,
        FlaggedDraws::Fail,
        policy,
        false,
        None,
    )
}

/// `lambda_max(T^-1 F)` for `T = L L^T` positive definite: the eigenvalues of `L^-1 F L^-T`.
#[allow(clippy::needless_range_loop)]
fn largest_share(total: &[Vec<f64>], part: &[Vec<f64>]) -> Result<f64> {
    let lower = mantra_model::cholesky(total)?;
    let d = total.len();
    // Column j of L^-1 F, by forward substitution.
    let solve = |columns: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let mut out = zero_matrix(d);
        for j in 0..d {
            for i in 0..d {
                let mut value = columns[i][j];
                for k in 0..i {
                    value -= lower[i][k] * out[k][j];
                }
                out[i][j] = value / lower[i][i];
            }
        }
        out
    };
    let left = solve(part);
    let transposed: Vec<Vec<f64>> = (0..d)
        .map(|i| (0..d).map(|j| left[j][i]).collect())
        .collect();
    let mut whitened = solve(&transposed);
    for i in 0..d {
        for j in 0..i {
            let mean = 0.5 * (whitened[i][j] + whitened[j][i]);
            whitened[i][j] = mean;
            whitened[j][i] = mean;
        }
    }
    let eigenvalues = mantra_model::eigen::symmetric_eigenvalues(&whitened)?;
    Ok(eigenvalues.into_iter().fold(0.0_f64, f64::max))
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn expected_information(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    flagged_draws: FlaggedDraws,
    policy: &RuntimePolicy,
    with_hessian: bool,
    quadrature: Option<usize>,
) -> Result<(LaplaceExpectedInformation, Vec<Vec<Vec<f64>>>)> {
    flagged_draws.validate()?;
    crate::population_conditional_nll_closure::require_single_level_laplace_closure(
        model,
        "laplace_expected_information",
    )?;
    if !(conditional_hessian_flag_below.is_finite() && conditional_hessian_flag_below >= 0.0) {
        return Err(MantraError::Validation(format!(
            "conditional_hessian_flag_below must be finite and nonnegative, not {conditional_hessian_flag_below}"
        )));
    }
    if draws.virtual_subjects < 2 {
        return Err(MantraError::Validation(
            "a Laplace expected information needs at least two virtual subjects per template \
             subject (its Monte Carlo error is reported)"
                .into(),
        ));
    }
    let parameters = theta_parameter_names(model);
    let d = parameters.len();
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: draws.seed,
        replicates: draws.virtual_subjects,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: draws.run_id.clone(),
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let mut failures = Vec::new();
    let mut virtual_subjects = Vec::new();
    // (template index, draw) of each virtual subject, in `virtual_subjects` order.
    let mut origin = Vec::new();
    for (index, subject) in template.subjects.iter().enumerate() {
        for draw in 0..draws.virtual_subjects {
            let simulated = simulate_subject_stochastic_record_keyed(model, subject, draw, &config)
                .and_then(|records| virtual_subject(model, subject, draw, &records));
            match simulated {
                Ok(virtual_subject) => {
                    virtual_subjects.push(virtual_subject);
                    origin.push((index, draw));
                }
                Err(error) => failures.push(LaplaceDrawFailure {
                    subject: subject.subject.clone(),
                    draw,
                    status: "simulation_failed".into(),
                    detail: Some(error.to_string()),
                }),
            }
        }
    }
    let total_records = virtual_subjects.iter().map(|s| s.events.len()).sum();
    let population = SegmentedPopulation {
        subjects: virtual_subjects,
        total_records,
        declarations: template.declarations.clone(),
    };
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..policy.clone()
    };
    let mut scores: Vec<Option<Vec<f64>>> = vec![None; population.subjects.len()];
    let mut hessians: Vec<Option<Vec<Vec<f64>>>> = vec![None; population.subjects.len()];
    let mut unconverged = std::collections::BTreeSet::new();
    // Each draw's mode and the audit of its conditional Hessian there (issue #271); the modes seed
    // the closure's own searches, which start where they end.
    let mut nearly_singular: std::collections::BTreeMap<SubjectId, String> = Default::default();
    // The flagged draws whose conditional Hessian has a factor: the ones `Counted` may keep.
    let mut countable = std::collections::BTreeSet::new();
    let mut smallest_prior_whitened_eigenvalue: Option<f64> = None;
    let mut cache = mantra_engine::SubjectModeCache::new();
    if !population.subjects.is_empty() && conditional_hessian_flag_below > 0.0 {
        let evaluation = mantra_engine::evaluate_population(model, &population, &capturing)?;
        cache.record_from_population(&evaluation);
        for block in mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
            model,
            &population,
            &capturing,
            &evaluation,
        ) {
            let subject = SubjectId(block.block.clone());
            // The one verdict every reader of a block's conditional Hessian applies (issue #346).
            use mantra_engine::prior_whitened_curvature::BlockAuditVerdict;
            let verdict = block.verdict(conditional_hessian_flag_below);
            if let BlockAuditVerdict::NotPositiveDefinite(curvature)
            | BlockAuditVerdict::NearlySingular(curvature)
            | BlockAuditVerdict::Clear(curvature) = &verdict
            {
                if let Some(smallest) = curvature.curvature.eigenvalues.first().copied() {
                    smallest_prior_whitened_eigenvalue = Some(
                        smallest_prior_whitened_eigenvalue
                            .map_or(smallest, |m: f64| m.min(smallest)),
                    );
                }
            }
            match verdict {
                BlockAuditVerdict::NotAudited { detail, .. } => {
                    nearly_singular.insert(subject, format!("not audited: {detail}"));
                }
                BlockAuditVerdict::NotPositiveDefinite(_) => {
                    nearly_singular.insert(
                        subject,
                        "conditional Hessian not positive definite: no Laplace term".into(),
                    );
                }
                BlockAuditVerdict::NearlySingular(curvature) => {
                    let smallest = curvature.curvature.smallest();
                    countable.insert(subject.clone());
                    nearly_singular.insert(
                        subject,
                        format!(
                            "smallest prior-whitened eigenvalue {smallest:.3e} below {conditional_hessian_flag_below}"
                        ),
                    );
                }
                BlockAuditVerdict::Clear(_) => {}
            }
        }
    }
    if !population.subjects.is_empty() {
        let position: std::collections::BTreeMap<SubjectId, usize> = population
            .subjects
            .iter()
            .enumerate()
            .map(|(i, s)| (s.subject.clone(), i))
            .collect();
        if let Some(nodes) = quadrature {
            let closure = if with_hessian {
                crate::agq_closure::population_agq_nll_observed_hessian_cached
            } else {
                crate::agq_closure::population_agq_nll_gradient_cached
            };
            match closure(
                model,
                &population,
                &capturing,
                mantra_model::AgqSpec::from(nodes),
                Some(&cache),
            ) {
                Ok(closure) => {
                    for contribution in closure.gradient.subjects {
                        scores[position[&contribution.subject]] = Some(contribution.values);
                    }
                    for contribution in closure.hessian.into_iter().flat_map(|h| h.subjects) {
                        hessians[position[&contribution.subject]] = Some(contribution.values);
                    }
                    unconverged.extend(closure.unconverged_subjects);
                }
                Err(MantraError::Numerical(_)) => {}
                Err(other) => return Err(other),
            }
        } else if with_hessian {
            match population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
                model,
                &population,
                &capturing,
                Some(&cache),
            ) {
                Ok((gradient, hessian, _, stopped_short, _)) => {
                    for contribution in gradient.subjects {
                        scores[position[&contribution.subject]] = Some(contribution.values);
                    }
                    for contribution in hessian.subjects {
                        hessians[position[&contribution.subject]] = Some(contribution.values);
                    }
                    unconverged.extend(stopped_short);
                }
                // Every virtual subject failed: each is listed below with no score.
                Err(MantraError::Numerical(_)) | Err(MantraError::Unsupported(_)) => {}
                Err(other) => return Err(other),
            }
        } else {
            match crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_cached(
                model,
                &population,
                &capturing,
                Some(&cache),
            ) {
                Ok(adjoint) => {
                    if adjoint.gradient.gradient.parameters != parameters {
                        return Err(MantraError::Numerical(
                            "the adjoint gradient's coordinates differ from the closure's".into(),
                        ));
                    }
                    for contribution in adjoint.gradient.subjects {
                        scores[position[&contribution.subject]] = Some(contribution.values);
                    }
                    unconverged.extend(adjoint.unconverged_subjects);
                }
                Err(MantraError::Numerical(_)) | Err(MantraError::Unsupported(_)) => {}
                Err(other) => return Err(other),
            }
        }
    }
    let counting = !flagged_draws.is_fail();
    let mut flagged = Vec::new();
    // Rows of `population` the totals keep although the audit flagged them.
    let mut kept_flagged = std::collections::BTreeSet::new();
    for (i, subject) in population.subjects.iter().enumerate() {
        let (index, draw) = origin[i];
        let template_id = template.subjects[index].subject.clone();
        let (status, detail) = if scores[i].is_none() || (with_hessian && hessians[i].is_none()) {
            (Some("evaluation_failed"), None)
        } else if unconverged.contains(&subject.subject) {
            (Some("mode_search_stopped_short"), None)
        } else if let Some(detail) = nearly_singular.get(&subject.subject) {
            (
                Some("nearly_singular_conditional_hessian"),
                Some(detail.clone()),
            )
        } else {
            (None, None)
        };
        if let Some(status) = status {
            let record = LaplaceDrawFailure {
                subject: template_id,
                draw,
                status: status.into(),
                detail,
            };
            if counting
                && status == "nearly_singular_conditional_hessian"
                && countable.contains(&subject.subject)
            {
                kept_flagged.insert(i);
                flagged.push(record);
            } else {
                failures.push(record);
            }
        }
    }
    let template_order = |a: &LaplaceDrawFailure, b: &LaplaceDrawFailure| {
        let ia = template
            .subjects
            .iter()
            .position(|s| s.subject == a.subject);
        let ib = template
            .subjects
            .iter()
            .position(|s| s.subject == b.subject);
        (ia, a.draw).cmp(&(ib, b.draw))
    };
    failures.sort_by(template_order);
    flagged.sort_by(template_order);
    let failed: std::collections::BTreeSet<(SubjectId, usize)> = failures
        .iter()
        .map(|f| (f.subject.clone(), f.draw))
        .collect();
    let mut subjects = Vec::with_capacity(template.subjects.len());
    let mut score_total = Some(zero_matrix(d));
    let mut hessian_total = Some(zero_matrix(d));
    let mut score_variance = zero_matrix(d);
    let mut hessian_variance = zero_matrix(d);
    let mut mean_score = Some(vec![0.0; d]);
    let mut mean_score_variance = vec![0.0; d];
    // The flagged draws' part of the score total, `F` (see the module doc).
    let mut flagged_score = zero_matrix(d);
    let mut grouped_scores = Vec::new();
    for (index, subject) in template.subjects.iter().enumerate() {
        let complete = (0..draws.virtual_subjects)
            .all(|draw| !failed.contains(&(subject.subject.clone(), draw)));
        if !complete {
            subjects.push(LaplaceSubjectInformation {
                subject: subject.subject.clone(),
                score: None,
                hessian: None,
            });
            score_total = None;
            hessian_total = None;
            mean_score = None;
            continue;
        }
        let rows: Vec<usize> = origin
            .iter()
            .enumerate()
            .filter(|(_, (i, _))| *i == index)
            .map(|(row, _)| row)
            .collect();
        let outer_products: Vec<Vec<Vec<f64>>> = rows
            .iter()
            .map(|&r| outer(scores[r].as_ref().expect("complete")))
            .collect();
        for (k, &r) in rows.iter().enumerate() {
            if kept_flagged.contains(&r) {
                for a in 0..d {
                    for b in 0..d {
                        flagged_score[a][b] += outer_products[k][a][b] / rows.len() as f64;
                    }
                }
            }
        }
        grouped_scores.push(
            rows.iter()
                .map(|&r| scores[r].clone().expect("complete"))
                .collect::<Vec<_>>(),
        );
        let hessian_samples: Vec<Vec<Vec<f64>>> = rows
            .iter()
            .map(|&r| hessians[r].clone().unwrap_or_else(|| zero_matrix(d)))
            .collect();
        let (score_mean, score_error) = mean_and_error(&outer_products);
        let (hessian_mean, hessian_error) = mean_and_error(&hessian_samples);
        let n = rows.len() as f64;
        for a in 0..d {
            let values: Vec<f64> = rows
                .iter()
                .map(|&r| scores[r].as_ref().unwrap()[a])
                .collect();
            let m = values.iter().sum::<f64>() / n;
            let v = values.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
            if let Some(total) = mean_score.as_mut() {
                total[a] += m;
            }
            mean_score_variance[a] += v / n;
            for b in 0..d {
                if let Some(total) = score_total.as_mut() {
                    total[a][b] += score_mean[a][b];
                }
                if let Some(total) = hessian_total.as_mut() {
                    total[a][b] += hessian_mean[a][b];
                }
                score_variance[a][b] += score_error[a][b].powi(2);
                hessian_variance[a][b] += hessian_error[a][b].powi(2);
            }
        }
        subjects.push(LaplaceSubjectInformation {
            subject: subject.subject.clone(),
            score: Some(score_mean),
            hessian: with_hessian.then_some(hessian_mean),
        });
    }
    let sqrt = |m: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        m.into_iter()
            .map(|row| row.into_iter().map(f64::sqrt).collect())
            .collect()
    };
    let complete = score_total.is_some();
    let mut unqualified_because = Vec::new();
    let mut flagged_information_share = None;
    if let (
        Some(total),
        FlaggedDraws::Counted {
            max_information_share,
        },
    ) = (&score_total, flagged_draws)
    {
        if !flagged.is_empty() {
            match largest_share(total, &flagged_score) {
                Ok(share) => {
                    flagged_information_share = Some(share);
                    if share > max_information_share {
                        unqualified_because.push(format!(
                            "{} of {} virtual subjects flagged by the conditional-Hessian audit \
                             (below {conditional_hessian_flag_below}) supply {share:.3e} of the \
                             score outer product in one direction, above the declared \
                             {max_information_share}",
                            flagged.len(),
                            template.subjects.len() * draws.virtual_subjects
                        ));
                    }
                }
                Err(error) => unqualified_because.push(format!(
                    "the flagged draws' share of the score outer product could not be measured: \
                     the total has no Cholesky factor ({error})"
                )),
            }
        }
    }
    Ok((
        LaplaceExpectedInformation {
            parameters,
            draws: draws.clone(),
            score_standard_error: complete.then(|| sqrt(score_variance)),
            hessian_standard_error: (complete && with_hessian).then(|| sqrt(hessian_variance)),
            mean_score_standard_error: complete
                .then(|| mean_score_variance.into_iter().map(f64::sqrt).collect()),
            score: score_total,
            hessian: hessian_total.filter(|_| with_hessian),
            mean_score,
            subjects,
            failures,
            conditional_hessian_flag_below,
            smallest_prior_whitened_eigenvalue,
            flagged_draws,
            flagged,
            flagged_information_share,
            unqualified_because,
            expectation: if let Some(nodes) = quadrature {
                format!(
                    "Monte Carlo expectation over {} virtual subjects per template subject \
                     simulated from the model with record-keyed draws (seed {}): E[s s^T]{} of the \
                     adaptive Gauss-Hermite marginal likelihood at {nodes} nodes an effect",
                    draws.virtual_subjects,
                    draws.seed,
                    if with_hessian { " and E[H]" } else { "" }
                )
            } else if with_hessian {
                format!(
                "Monte Carlo expectation over {} virtual subjects per template subject simulated \
                 from the model with record-keyed draws (seed {}): E[s s^T] and E[H] of the exact \
                 laplace_nll score and observed Hessian",
                draws.virtual_subjects, draws.seed
            )
            } else {
                format!(
                "Monte Carlo expectation over {} virtual subjects per template subject simulated \
                 from the model with record-keyed draws (seed {}): E[s s^T] of the exact \
                 laplace_nll score, each from one implicit adjoint solve (no observed Hessian)",
                draws.virtual_subjects, draws.seed
            )
            },
            random_effect_treatment: if quadrature.is_some() {
                "marginalized by adaptive Gauss-Hermite quadrature per virtual subject, its nodes \
                 differentiated through the conditional mode and the Hessian scale"
                    .into()
            } else {
                "marginalized via the Laplace approximation per virtual subject; \
             conditional mode differentiated exactly through the implicit function theorem"
                    .into()
            },
        },
        grouped_scores,
    ))
}
