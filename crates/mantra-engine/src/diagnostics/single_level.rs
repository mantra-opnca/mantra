//! The report of a plan whose random effects are all the subjects' own.

use std::borrow::Cow;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};

use super::npde;
use super::residuals::{
    linearize, refuse_subject_scored, residual_records, LatentPriorLaw, ObservedRecords,
    RecordPrediction, SubjectNpde, SubjectResiduals, UnavailableNotes, RESIDUAL_DEFINITIONS,
};
use super::{
    shrinkage, DiagnosticsConfig, DiagnosticsProvenance, DiagnosticsSection, EvaluationFailures,
    IovLumpedGroupDiagnostic, PopulationDiagnostics, SubjectDiagnostic, SubjectEvaluationFailure,
    SubjectIndividualParameter, SubjectTransformedEta, UnavailableSection,
    DIAGNOSTICS_REPORT_SCHEMA,
};
use crate::iov_lumped;
use crate::prior_whitening::PriorWhitening;
use crate::simulate::simulate_subject_stochastic;
use crate::{simulate_subject_predictions, PopulationEvaluation, PredictionSensitivity};

/// The seed a report's keyed draws use where the request names none.
pub(super) const DEFAULT_SEED: u64 = 20260901;

/// Dispatches to the masked-eta sibling for a model with one or more `iov_lumped` declarations
/// (issue #183 RQ-d), otherwise the ordinary first-order-only `simulate_subject_with_
/// sensitivities` — the same dispatch idiom `mantra-information`'s own `subject_sensitivities`
/// uses for the `rtr`-gap fix, applied here so `compute_population_diagnostics`'s CWRES/IWRES
/// computation (the only remaining unmasked call in this function) also reaches an `iov_lumped`
/// model.
fn subject_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    if model.iov_lumped.is_empty() {
        // Issue #425: through the subject's kernel program where it has one, bit for bit.
        crate::kernel_program::simulate_subject_with_sensitivities(
            model,
            subject,
            eta,
            generic_ode_solver,
        )
    } else {
        iov_lumped::simulate_subject_with_iov_lumped_sensitivities(model, subject, eta)
    }
}

/// One subject's part of the report.
struct SubjectSections {
    diagnostic: SubjectDiagnostic,
    posterior_variances: Vec<f64>,
    residuals: SubjectResiduals,
    notes: UnavailableNotes,
}

/// The subject's individual parameters at `eta`. A series-backed covariate has no single
/// subject-constant value over a subject's timeline (issue #218): this scalar report is a t = 0
/// snapshot, the value every closed-form kernel seeds its first evaluation from.
fn individual_parameters(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<SubjectIndividualParameter>> {
    let bound;
    let model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        let (_, _, active) = crate::initial_series_covariate_state(model, subject)?;
        bound = model
            .with_covariates(&active.numeric)?
            .with_categorical_covariates(&active.categorical)?;
        &bound
    };
    Ok(model
        .evaluate_all_individual_parameters(eta)?
        .into_iter()
        .map(|(name, value)| SubjectIndividualParameter { name, value })
        .collect())
}

/// The declared subject-level transforms' values at `eta` (issue #110).
pub(super) fn transformed_etas(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<Vec<SubjectTransformedEta>> {
    let fixed_values: BTreeMap<SemanticId, f64> = model
        .model
        .parameters
        .iter()
        .map(|parameter| (parameter.id.clone(), parameter.value))
        .collect();
    model
        .random_effect_transforms
        .iter()
        .filter(|declaration| {
            declaration.level == mantra_model::RandomEffectTransformLevel::Subject
        })
        .map(|declaration| {
            let raw_z = eta[declaration.effect_index];
            Ok(SubjectTransformedEta {
                declaration: declaration.id.0.clone(),
                effect: declaration.effect.0.clone(),
                raw_z,
                transformed_value: mantra_model::evaluate_random_effect_transform_value(
                    &declaration.transform,
                    &fixed_values,
                    raw_z,
                )?,
            })
        })
        .collect()
}

/// What each posterior variance removed of its prior variance, in percent.
pub(super) fn individual_shrinkage(prior: &[f64], posterior: &[f64]) -> Vec<f64> {
    prior
        .iter()
        .zip(posterior)
        .map(|(&prior, posterior)| {
            if prior > 0.0 {
                (1.0 - posterior / prior) * 100.0
            } else {
                0.0
            }
        })
        .collect()
}

/// One subject's sections at its conditional mode `eta`.
fn subject_sections(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
    seed: u64,
) -> Result<SubjectSections> {
    let solver = policy.generic_ode_solver;
    let mut notes = UnavailableNotes::default();

    // This subject's declared covariate values, if the model reads any (issues #60, #187, #219).
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);

    // Predictions at eta = 0 (PRED) and at the mode (IPRED with its sensitivities).
    // `simulate_subject_predictions` (not the public `simulate_subject`): a residual-effect binding
    // (issue #81 axis 3) only ever perturbs the residual scale, never the mean computed here.
    let at_prior = simulate_subject_predictions(model, subject, &vec![0.0; eta.len()], solver)?;
    let at_mode = subject_sensitivities(model, subject, eta, solver)?;
    let records = at_prior
        .into_iter()
        .zip(at_mode)
        .map(|(at_prior, at_mode)| {
            let endpoint = at_mode.prediction.endpoint;
            Ok(RecordPrediction {
                at_prior,
                residual_at_prior: Cow::Borrowed(model.endpoint_residual(endpoint)),
                // A subject-level residual-effect binding's scale depends on the mode.
                residual_at_mode: model.resolved_endpoint_residual(endpoint, eta, &[])?,
                at_mode: at_mode.prediction,
                jacobian: at_mode.eta_derivatives,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    // The diagonal of the posterior covariance, from the conditional Hessian in the basis where
    // the eta prior is the identity.
    let posterior_variances = crate::eta_posterior_variances(model, subject, eta, solver)?;
    let prior_variances: Vec<f64> = (0..eta.len()).map(|k| model.omega[k][k]).collect();

    let observed = [ObservedRecords::of(&records, &mut notes)];
    let prior = LatentPriorLaw {
        covariance: model.omega.clone(),
        whitening: PriorWhitening::single(model.omega_lower()?.to_vec())?,
    };
    let npde = if config.npde_replicates > 0 {
        let simulation = npde::simulation(config, seed, solver);
        npde::subject_npde(
            &subject.subject,
            &observed[0],
            config.npde_replicates,
            seed,
            |replicate| simulate_subject_stochastic(model, subject, replicate, &simulation),
        )?
    } else {
        SubjectNpde::default()
    };
    let linearized = &linearize(&observed, eta, &prior)?[0];
    let residuals = residual_records(
        model,
        &subject.subject,
        &records,
        linearized,
        &npde,
        seed,
        &mut notes,
    )?;
    Ok(SubjectSections {
        diagnostic: SubjectDiagnostic {
            subject: subject.subject.clone(),
            eta: eta.to_vec(),
            eta_standard_errors: posterior_variances.iter().map(|v| v.sqrt()).collect(),
            individual_parameters: individual_parameters(model, subject, eta)?,
            individual_shrinkage_percent: individual_shrinkage(
                &prior_variances,
                &posterior_variances,
            ),
            information_distance: linearized.information_distance,
            mean_leverage: linearized.mean_leverage(),
            transformed_etas: transformed_etas(model, eta)?,
        },
        posterior_variances,
        residuals,
        notes,
    })
}

/// Refuses a plan this report has no section for.
fn refuse_unsupported(model: &ExecutableModelPlan) -> Result<()> {
    // Issue #22: these residuals read records as independent given the random effects; a plan
    // with process noise has its standardized innovations (`sde_kalman::innovations`) instead.
    crate::sde_kalman::refuse(
        model,
        "compute_population_diagnostics (residuals of records independent given eta; read \
         `sde_kalman::innovations` for the standardized innovations)",
    )?;
    if model.occasion_block.is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support an occasion-level model; use \
             compute_population_diagnostics_for_occasion_block (issue #52)"
                .into(),
        ));
    }
    // Issue #212: PRED, CWRES, NPDE and eta shrinkage are taken against the marginal prior
    // N(0, Omega); a FREM subject's prior is conditional on its observed covariates. A FREM
    // evaluation's own subjects carry the conditional modes and individual predictions.
    if model.frem().is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support a FREM model (issue #212): PRED, \
             CWRES, NPDE and shrinkage are defined against the marginal random-effect prior, \
             and a FREM subject's prior is conditional on its covariates; the conditional modes \
             and individual predictions are in the population evaluation"
                .into(),
        ));
    }
    refuse_subject_scored(model, "compute_population_diagnostics")?;
    // Issue #175: same reasoning as the hidden_markov_likelihood rejection above — IWRES/CWRES/
    // NPDE/epsilon-shrinkage assume one continuous eta per subject, but a `population_mixture`
    // subject's residual depends on which class it belongs to, which is itself only known up to a
    // posterior probability. `mantra classify` (issue #175's classification diagnostic) reports
    // per-subject class posteriors instead — the mixture analogue of `mantra decode`'s state
    // posteriors above.
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support a population_mixture model: IWRES, \
             CWRES, NPDE and epsilon shrinkage assume one continuous eta per subject; use the \
             per-subject mixture classification (posterior class probabilities) reported \
             alongside evaluate-population/simulate instead"
                .into(),
        ));
    }
    Ok(())
}

/// The report's sections over the evaluated subjects, and the failures beside them.
///
/// A subject whose evaluation failed is in no section and is counted in `evaluation_failures`
/// (issue #512). Where this report's own computation fails on an evaluated subject, that is an
/// error, or one more counted failure under the policy's `capture_subject_failures`.
pub fn compute_population_diagnostics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    refuse_unsupported(model)?;
    if evaluation.is_failed() {
        return Err(MantraError::Validation(format!(
            "cannot compute population diagnostics on a failed population evaluation: {}",
            evaluation
                .population_failure
                .as_deref()
                .unwrap_or("no subject was evaluated")
        )));
    }
    let mut subjects: Vec<_> = population.subjects.iter().collect();
    subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
    let evaluated: BTreeMap<_, _> = evaluation
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let mut failures: Vec<SubjectEvaluationFailure> = evaluation
        .failures
        .iter()
        .map(|failure| SubjectEvaluationFailure {
            subject: failure.subject.clone(),
            group: None,
            stage: Some(failure.stage),
            reason: failure.message.clone(),
        })
        .collect();
    if subjects.len() != evaluated.len() + failures.len() {
        return Err(MantraError::Validation(format!(
            "population subject count ({}) does not match evaluation subject count ({})",
            subjects.len(),
            evaluated.len() + failures.len()
        )));
    }
    let mut work = Vec::with_capacity(evaluated.len());
    for subject in &subjects {
        match evaluated.get(&subject.subject) {
            Some(evaluation) => work.push((*subject, *evaluation)),
            None if failures.iter().any(|f| f.subject == subject.subject) => {}
            None => {
                return Err(MantraError::Validation(format!(
                    "evaluation missing for subject {}",
                    subject.subject.0
                )))
            }
        }
    }

    let seed = config.npde_seed.unwrap_or(DEFAULT_SEED);
    let outcomes = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &work,
        |(subject, evaluation)| {
            subject_sections(model, subject, &evaluation.eta, policy, config, seed)
        },
    );

    let mut subject_diagnostics = Vec::with_capacity(work.len());
    let mut residuals = SubjectResiduals::default();
    let mut etas = Vec::with_capacity(work.len());
    let mut posterior_variances = Vec::with_capacity(work.len());
    let mut notes = UnavailableNotes::default();
    for ((subject, _), outcome) in work.iter().zip(outcomes) {
        let sections = match outcome {
            Ok(sections) => sections,
            Err(error) if policy.capture_subject_failures => {
                failures.push(SubjectEvaluationFailure {
                    subject: subject.subject.clone(),
                    group: None,
                    stage: None,
                    reason: error.to_string(),
                });
                continue;
            }
            Err(error) => return Err(error),
        };
        etas.push(sections.diagnostic.eta.clone());
        subject_diagnostics.push(sections.diagnostic);
        posterior_variances.push(sections.posterior_variances);
        residuals.append(sections.residuals);
        notes.append(sections.notes);
    }

    let run_shash = config.enable_shash.unwrap_or(etas.len() >= 10);
    let mut unavailable_sections = Vec::new();
    if model.eta_dimension() == 0 {
        for section in [
            DiagnosticsSection::EtaShrinkage,
            DiagnosticsSection::InformationDistance,
        ] {
            unavailable_sections.push(UnavailableSection::new(
                section,
                "the model declares no random effect",
            ));
        }
    }
    if residuals.iwres.is_empty() {
        unavailable_sections.push(UnavailableSection::new(
            DiagnosticsSection::EpsilonShrinkage,
            "no observed record has an individually weighted residual",
        ));
    }

    let npde_requested = config.npde_replicates > 0;
    let provenance = DiagnosticsProvenance {
        cwres_linearization:
            "FOCE/Laplace first-order Jacobian around empirical Bayes mode eta_hat".into(),
        npde_replicates: npde_requested.then_some(config.npde_replicates),
        npde_seed: npde_requested.then_some(seed),
        shrinkage_definition: SHRINKAGE_DEFINITION.into(),
        geometry_metric: GEOMETRY_METRIC.into(),
        residual_definitions: Some(RESIDUAL_DEFINITIONS.into()),
    };

    let crate::effect_variability::ParameterVariabilities {
        reported: variability,
        unavailable: unavailable_variability,
    } = crate::effect_variability::extract_parameter_variabilities(model);

    // Every per-subject call above reaches an `iov_lumped` model through its own dispatch, and its
    // group etas are ordinary members of the eta vector (issue #183): this only names which of
    // them share one declaration.
    let iov_lumped_groups = model
        .iov_lumped
        .iter()
        .map(|decl| IovLumpedGroupDiagnostic {
            declaration: decl.id.0.clone(),
            parameter: decl.parameter.0.clone(),
            rule: decl.rule.clone(),
            max_groups: decl.max_groups,
            group_eta_names: decl
                .eta_indices
                .iter()
                .map(|&index| model.eta_ids[index].0.clone())
                .collect(),
        })
        .collect();

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: shrinkage::eta_shrinkage(model, &etas, &posterior_variances, run_shash),
        epsilon_shrinkage: shrinkage::epsilon_shrinkage(model, &residuals.iwres, &residuals.npde),
        subjects: subject_diagnostics,
        residuals: residuals.records,
        provenance,
        unavailable_residuals: notes.into_report(model),
        variability,
        unavailable_variability,
        unavailable_sections,
        evaluation_failures: EvaluationFailures::of(subjects.len(), failures),
        kappa_shrinkage: None,
        kappa_group_shrinkage: None,
        eta_level_diagnostics_computed: true,
        iov_lumped_groups,
        latent_effects: crate::latent_effect_scales(model),
    })
}

pub(super) const SHRINKAGE_DEFINITION: &str = "sd_shrinkage = 1 - SD(EBE)/omega; var_shrinkage = 1 - Var(EBE)/omega^2; epsilon_shrinkage = 1 - SD(IWRES)";

pub(super) const GEOMETRY_METRIC: &str = "d_info^2 = eta_hat^T (J^T Sigma^{-1} J) eta_hat; leverage = diag(J (J^T Sigma^{-1} J + Omega^{-1})^{-1} J^T Sigma^{-1})";
