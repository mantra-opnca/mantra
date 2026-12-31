//! The report of a plan whose random effects are all the subjects' own.

use std::borrow::Cow;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};

use super::availability::Availability;
use super::joined::{settle, Beside, Joined, Request, SubjectSections};
use super::residuals::{
    linearize, residual_records, LatentPriorLaw, LinearizedMember, ObservedRecords,
    RecordPrediction, SubjectNpde, SubjectResiduals, UnavailableNotes,
};
use super::{
    frem, mixture, npde, shrinkage, DiagnosticsConfig, MixtureClassDiagnostics, MixtureDiagnostics,
    PopulationDiagnostics, ResidualRecord, SubjectDiagnostic, SubjectEvaluationFailure,
    SubjectIndividualParameter, SubjectInnovation, SubjectTransformedEta,
};
use crate::geometric::{declared_geometry, is_knot, MeasuredRecords};
use crate::hidden_markov_decoding::decode_subject;
use crate::iov_lumped;
use crate::prior_whitening::PriorWhitening;
use crate::simulate::simulate_subject_stochastic;
use crate::{
    simulate_subject_predictions, PopulationEvaluation, Prediction, PredictionSensitivity,
    SubjectEvaluation,
};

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

/// The subject's individual parameters at `eta` and its group's effects `group`. A series-backed
/// covariate has no single subject-constant value over a subject's timeline (issue #218): this
/// scalar report is a t = 0 snapshot, the value every closed-form kernel seeds its first evaluation
/// from.
pub(super) fn individual_parameters(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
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
        .evaluate_all_individual_parameters_in_group(eta, group)?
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

/// What each posterior variance removed of its prior variance, in percent. A prior variance of zero
/// has none of it to remove, and the entry is written 0.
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

/// One subject's sections at its conditional mode in `model`, which is the population's plan or
/// that plan bound to one class. NPDE is taken where the request asks for it and `with_npde`, from
/// simulations of `simulated`: the population's plan, which draws a class where there are several.
fn subject_sections(
    model: &ExecutableModelPlan,
    simulated: &ExecutableModelPlan,
    subject: &SubjectEvents,
    evaluation: &SubjectEvaluation,
    request: &Request<'_>,
    with_npde: bool,
) -> Result<(SubjectSections, ObservedRecords)> {
    let solver = request.policy.generic_ode_solver;
    let eta = &evaluation.eta;
    let mut notes = UnavailableNotes::default();
    let population_plan = model;

    // This subject's declared covariate values, if the model reads any (issues #60, #187, #219).
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);

    // The diagonal of the posterior covariance, from the conditional Hessian in the basis where
    // the eta prior is the identity.
    let posterior_variances = crate::eta_posterior_variances(model, subject, eta, solver)?;
    let prior_variances: Vec<f64> = (0..eta.len()).map(|k| model.omega[k][k]).collect();
    let mut diagnostic = SubjectDiagnostic {
        subject: subject.subject.clone(),
        eta: eta.to_vec(),
        eta_standard_errors: posterior_variances.iter().map(|v| v.sqrt()).collect(),
        individual_parameters: individual_parameters(model, subject, eta, &[])?,
        individual_shrinkage_percent: individual_shrinkage(&prior_variances, &posterior_variances),
        information_distance: None,
        mean_leverage: None,
        transformed_etas: transformed_etas(model, eta)?,
    };

    // A subject's records under process noise are not independent given its effects (issue #22):
    // they have innovations, and none of the residuals below.
    if crate::sde_kalman::applies(model) {
        let innovations = crate::sde_kalman::innovations(population_plan, subject, eta)?
            .into_iter()
            .map(|record| SubjectInnovation {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                endpoint: super::residuals::endpoint_name(model, record.endpoint),
                innovation: record.innovation,
                variance: record.variance,
                standardized: record.standardized,
            })
            .collect();
        let residuals = SubjectResiduals {
            records: evaluation
                .predictions
                .iter()
                .map(|row| ResidualRecord::of_data(model, row))
                .collect(),
            ..Default::default()
        };
        return Ok((
            SubjectSections {
                diagnostic,
                posterior_variances,
                residuals,
                notes,
                decodings: Vec::new(),
                measured: Vec::new(),
                innovations,
                frem: None,
            },
            ObservedRecords::default(),
        ));
    }

    // The effects' prior: Omega about zero, or, for a FREM subject, its law given the recorded
    // covariates (issue #212), which an observed ordinal covariate leaves without a closed form.
    let is_frem = model.frem().is_some();
    let conditional = if is_frem {
        frem::conditional_prior(model)?
    } else {
        None
    };
    let own_prior;
    let prior = match &conditional {
        Some(conditional) => Some((&conditional.mean[..], &conditional.law)),
        None if is_frem => None,
        None => {
            own_prior = (
                vec![0.0; eta.len()],
                LatentPriorLaw {
                    covariance: model.omega.clone(),
                    whitening: PriorWhitening::single(model.omega_lower()?.to_vec())?,
                },
            );
            Some((&own_prior.0[..], &own_prior.1))
        }
    };

    // Predictions at the prior mean (PRED) and at the mode (IPRED with its sensitivities).
    // `simulate_subject_predictions` (not the public `simulate_subject`): a residual-effect binding
    // (issue #81 axis 3) only ever perturbs the residual scale, never the mean computed here.
    let at_prior = match prior {
        Some((mean, _)) => simulate_subject_predictions(model, subject, mean, solver)?
            .into_iter()
            .map(Some)
            .collect(),
        None => Vec::new(),
    };
    let at_mode = subject_sensitivities(model, subject, eta, solver)?;
    let measured = measured(model, subject, request, || {
        at_mode.iter().map(|row| row.prediction.clone()).collect()
    })?;
    let records = at_prior
        .into_iter()
        .chain(std::iter::repeat(None))
        .zip(at_mode)
        // A curve's knots are predicted with the records and are none (issue #501).
        .filter(|(_, at_mode)| !is_knot(at_mode.prediction.source_row))
        .map(|(at_prior, at_mode)| {
            let endpoint = at_mode.prediction.endpoint;
            Ok(RecordPrediction {
                scored_alone: request.available.scored_alone[endpoint],
                at_prior,
                residual_at_prior: Cow::Borrowed(model.endpoint_residual(endpoint)),
                // A subject-level residual-effect binding's scale depends on the mode.
                residual_at_mode: model.resolved_endpoint_residual(endpoint, eta, &[])?,
                at_mode: at_mode.prediction,
                jacobian: at_mode.eta_derivatives,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let observed = [ObservedRecords::of(&records, &mut notes)];
    let npde = if with_npde && request.config.npde_replicates > 0 {
        subject_npde(simulated, model, subject, &observed[0], request)?
    } else {
        SubjectNpde::default()
    };
    let linearized = match prior {
        // The linearization is about the mode and is read at the prior mean, so what enters it is
        // the mode's distance from that mean.
        Some((mean, law)) => {
            let displacement: Vec<f64> = if is_frem {
                eta.iter().zip(mean).map(|(eta, mean)| eta - mean).collect()
            } else {
                eta.to_vec()
            };
            let mut member = linearize(&observed, &displacement, law)?.remove(0);
            if !request.available.every_record_is_scored_alone() {
                // Their information is over every endpoint's records.
                member.forget_information();
            }
            member
        }
        None => LinearizedMember::unavailable(frem::ORDINAL),
    };
    let residuals = residual_records(
        model,
        &subject.subject,
        &records,
        &linearized,
        &npde,
        request.seed,
        &mut notes,
    )?;
    diagnostic.information_distance = linearized.information_distance;
    diagnostic.mean_leverage = linearized.mean_leverage();
    let decodings = if request.available.hidden_chain {
        decode_subject(model, subject, eta, solver, request.seed)?
    } else {
        Vec::new()
    };
    let frem = is_frem
        .then(|| {
            frem::subject_diagnostic(model, subject, conditional.as_ref(), &posterior_variances)
        })
        .transpose()?;
    let [observed] = observed;
    Ok((
        SubjectSections {
            diagnostic,
            posterior_variances,
            residuals,
            notes,
            decodings,
            measured,
            innovations: Vec::new(),
            frem,
        },
        observed,
    ))
}

/// The subject's records of each `geometric_distance` endpoint against the curve `predictions`
/// gives, which hold the endpoint's knots.
pub(super) fn measured(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    request: &Request<'_>,
    predictions: impl Fn() -> Vec<Prediction>,
) -> Result<Vec<(usize, MeasuredRecords)>> {
    let several = model.endpoints.len() > 1;
    request
        .available
        .geometric
        .iter()
        .map(|&index| {
            let geometry = declared_geometry(model, index)?.expect("a geometric endpoint");
            let id = &model.endpoints[index].id;
            let records = geometry.measure(subject, (index, id), several, || Ok(predictions()));
            Ok((index, records))
        })
        .collect()
}

/// The subject's NPDE from simulations of `simulated`: a FREM plan's given the subject's recorded
/// covariates, a mixture's over its classes, any other plan's as `bound` to the subject.
fn subject_npde(
    simulated: &ExecutableModelPlan,
    bound: &ExecutableModelPlan,
    subject: &SubjectEvents,
    observed: &ObservedRecords,
    request: &Request<'_>,
) -> Result<SubjectNpde> {
    let simulation = npde::simulation(
        request.config,
        request.seed,
        request.policy.generic_ode_solver,
    );
    npde::subject_npde(
        simulated,
        &subject.subject,
        observed,
        request.config.npde_replicates,
        request.seed,
        |replicate| {
            if simulated.frem().is_some() {
                crate::frem::simulate_given_covariates(simulated, subject, replicate, &simulation)
            } else if simulated.population_mixture.is_some() {
                simulate_subject_stochastic(simulated, subject, replicate, &simulation)
            } else {
                simulate_subject_stochastic(bound, subject, replicate, &simulation)
            }
        },
    )
}

/// One subject of the population: its sections where its class is known (or there are none), and
/// its sections in each class it may belong to where some subject's is not.
struct SubjectOutcome {
    known: Option<SubjectSections>,
    /// `(class, posterior probability, sections)`.
    by_class: Vec<(usize, f64, SubjectSections)>,
    /// The rows of a subject whose class is not known, which hold its data and its NPDE.
    unassigned: Option<(SubjectResiduals, UnavailableNotes)>,
}

fn subject_outcome(
    model: &ExecutableModelPlan,
    classes: &ClassPlans,
    subject: &SubjectEvents,
    evaluation: &SubjectEvaluation,
    request: &Request<'_>,
) -> Result<SubjectOutcome> {
    let Some(detail) = &evaluation.mixture else {
        let (sections, _) = subject_sections(model, model, subject, evaluation, request, true)?;
        return Ok(SubjectOutcome {
            known: Some(sections),
            by_class: Vec::new(),
            unassigned: None,
        });
    };
    let known = detail.classes.len() == 1;
    let mut by_class = Vec::with_capacity(detail.classes.len());
    let mut observed = None;
    for class in &detail.classes {
        let index = classes.position(&class.class)?;
        let (sections, records) = subject_sections(
            &classes.plans[index],
            model,
            subject,
            &class.evaluation,
            request,
            known,
        )?;
        observed.get_or_insert(records);
        by_class.push((index, class.posterior_probability, sections));
    }
    let known = known.then(|| by_class[0].2.clone());
    let unassigned = match (&known, observed) {
        (None, Some(observed)) => {
            let npde = if request.config.npde_replicates > 0 {
                subject_npde(model, model, subject, &observed, request)?
            } else {
                SubjectNpde::default()
            };
            let (rows, no_npde) = by_class[0].2.residuals.without_class(&observed, npde);
            let mut notes = UnavailableNotes::default();
            if let Some(reason) = no_npde {
                for (endpoint, _) in (0..model.endpoints.len())
                    .zip(&request.available.scored_alone)
                    .filter(|(_, &alone)| alone)
                {
                    notes.note(endpoint, "npde", reason.clone());
                }
            }
            Some((rows, notes))
        }
        _ => None,
    };
    if !classes.ambiguous {
        by_class.clear();
    }
    Ok(SubjectOutcome {
        known,
        by_class,
        unassigned,
    })
}

/// A mixture's plan bound to each class, in model order; none for any other plan.
struct ClassPlans {
    ids: Vec<SemanticId>,
    plans: Vec<ExecutableModelPlan>,
    /// Whether some evaluated subject may belong to more than one class.
    ambiguous: bool,
}

impl ClassPlans {
    fn of(model: &ExecutableModelPlan, evaluation: &PopulationEvaluation) -> Result<Self> {
        let classes = model
            .population_mixture
            .as_ref()
            .map_or(&[][..], |mixture| &mixture.classes);
        Ok(Self {
            ids: classes.iter().map(|class| class.id.clone()).collect(),
            plans: classes
                .iter()
                .map(|class| crate::bind_mixture_class(model, class))
                .collect::<Result<_>>()?,
            ambiguous: evaluation.subjects.iter().any(|subject| {
                subject
                    .mixture
                    .as_ref()
                    .is_some_and(|mixture| mixture.classes.len() > 1)
            }),
        })
    }

    fn position(&self, class: &SemanticId) -> Result<usize> {
        self.ids.iter().position(|id| id == class).ok_or_else(|| {
            MantraError::Validation(format!(
                "the evaluation has a class {} the model does not declare",
                class.0
            ))
        })
    }
}

/// The report's sections over the evaluated subjects, and the failures beside them.
///
/// Every section the model defines is computed; one it does not define is named in
/// `unavailable_sections` (issue #512), and only an explicit request for it in `config` is an
/// error. A subject whose evaluation failed is in no section and is counted in
/// `evaluation_failures`. Where this report's own computation fails on an evaluated subject, that
/// is an error, or one more counted failure under the policy's `capture_subject_failures`.
pub fn compute_population_diagnostics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    if model.occasion_block.is_some() || !model.group_chain.is_empty() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support an occasion- or group-level model; \
             use the compute_population_diagnostics_for_* function of its structure (issues #52, \
             #81)"
                .into(),
        ));
    }
    let available = Availability::of(model);
    available.check_request(model, config)?;
    if evaluation.is_failed() {
        return Err(MantraError::Validation(format!(
            "cannot compute population diagnostics on a failed population evaluation: {}",
            evaluation
                .population_failure
                .as_deref()
                .unwrap_or("no subject was evaluated")
        )));
    }
    let knotted = crate::geometric::with_curve_knots(&model.model, population)?;
    let mut subjects: Vec<_> = knotted.subjects.iter().collect();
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

    let classes = ClassPlans::of(model, evaluation)?;
    if classes.ambiguous && config.enable_shash == Some(true) {
        return Err(MantraError::Unsupported(
            "enable_shash asks for the shape of one distribution of the subjects' estimates, and \
             a subject whose class is not known has one estimate in each class; the class blocks \
             carry the shrinkage of each"
                .into(),
        ));
    }
    let request = Request {
        policy,
        config,
        seed: config.npde_seed.unwrap_or(DEFAULT_SEED),
        available,
    };
    let outcomes = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &work,
        |(subject, evaluation)| subject_outcome(model, &classes, subject, evaluation, &request),
    );

    let outcomes = settle(
        outcomes,
        |index| (None, vec![work[index].0.subject.clone()]),
        policy,
        &mut failures,
    )?;

    let mut known = Vec::with_capacity(work.len());
    let mut by_class: Vec<Vec<(f64, SubjectSections)>> =
        classes.ids.iter().map(|_| Vec::new()).collect();
    let mut unassigned = SubjectResiduals::default();
    let mut unassigned_notes = UnavailableNotes::default();
    for outcome in outcomes {
        known.extend(outcome.known);
        for (class, probability, sections) in outcome.by_class {
            by_class[class].push((probability, sections));
        }
        if let Some((rows, notes)) = outcome.unassigned {
            unassigned.append(rows);
            unassigned_notes.append(notes);
        }
    }

    let run_shash = config.enable_shash.unwrap_or(known.len() >= 10);
    let mixture = model
        .population_mixture
        .is_some()
        .then(|| {
            let blocks = classes
                .ids
                .iter()
                .zip(&classes.plans)
                .zip(by_class)
                .filter(|(_, subjects)| !subjects.is_empty())
                .map(|((id, plan), subjects)| {
                    let (weights, sections) = subjects.into_iter().unzip();
                    let joined = Joined::of(plan, sections, Some(weights), false, &request)?;
                    Ok(MixtureClassDiagnostics {
                        class: id.clone(),
                        conditioning: mixture::CLASS_CONDITIONING.into(),
                        eta_shrinkage: joined.eta_shrinkage,
                        epsilon_shrinkage: joined.epsilon_shrinkage,
                        subjects: joined.subjects,
                        residuals: joined.residuals,
                        unavailable_residuals: joined.notes.into_report(model),
                        hidden_chains: joined.hidden_chains,
                        geometric_distance: joined.geometric_distance,
                        frem: joined.frem,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok::<_, MantraError>(MixtureDiagnostics {
                classification: crate::mixture_classification::compute_mixture_classification(
                    model, evaluation,
                )?,
                classes: blocks,
            })
        })
        .transpose()?;

    let mut joined = Joined::of(model, known, None, run_shash, &request)?;
    if classes.ambiguous {
        // Whole-population spreads and decodings would be over the subjects whose class happens to
        // be recorded: the class blocks hold every subject.
        joined.eta_shrinkage.clear();
        joined.epsilon_shrinkage =
            shrinkage::epsilon_shrinkage(model, &[], None, &npde_of(&joined, &unassigned));
        joined.hidden_chains = None;
        joined.geometric_distance.clear();
        joined.residuals.extend(unassigned.records);
        joined
            .residuals
            .sort_by(|left, right| left.subject.cmp(&right.subject));
        joined.notes.append(unassigned_notes);
        joined.frem = joined.frem.filter(|frem| !frem.subjects.is_empty());
    }

    Ok(joined.into_report(
        model,
        model_hash,
        &request,
        Beside {
            total_subjects: subjects.len(),
            failures,
            ambiguous_class: classes.ambiguous,
            mixture,
            ..Default::default()
        },
    ))
}

/// Every NPDE of the report's rows, for its spread.
fn npde_of(joined: &Joined, unassigned: &SubjectResiduals) -> Vec<f64> {
    let known = joined.residuals.iter().filter_map(|row| row.npde);
    known.chain(unassigned.npde.iter().copied()).collect()
}
