//! Which information kinds are defined for a model, and where each is evaluated (issue #512).
//!
//! A command that names a kind asks [`require_kind_support`] before it computes anything, so a
//! kind with no meaning for the model is refused before any solve, and a refusal can list the kinds
//! that have one ([`served_kinds`]) without running them. The rules are the operators' own, the scope
//! checks their entry points make and the plan's own answer on a per-record weight, and one more: an
//! average over draws has no meaning where a model-triggered event's time moves a jump of the
//! density. The records are asked only whether one is censored, which the expected curvature does not
//! define; an event a model does not accept stays with the operator.

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::InformationKind;

/// The random effects an information is evaluated at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationPoint {
    /// Zero, the prior mean.
    Zero,
    /// Each block's conditional mode given its records.
    ConditionalMode,
    /// The effects of each simulated or sampled draw.
    Draws,
}

/// The kinds `mantra information --kind` computes, in the order they are listed to a user.
pub const REQUESTED_KINDS: [InformationKind; 16] = [
    InformationKind::IndividualExpectedFimAtEtaZero,
    InformationKind::EventTimeExpectedInformationAtEtaZero,
    InformationKind::ConditionalGaussNewton,
    InformationKind::PopulationObservedHessian,
    InformationKind::PopulationLaplaceNllObservedHessian,
    InformationKind::PopulationConditionalNllObservedHessian,
    InformationKind::PopulationExpectedCurvatureNllObservedHessian,
    InformationKind::PopulationMixtureLaplaceNllObservedHessian,
    InformationKind::SubjectScoreOuterProduct,
    InformationKind::OmegaExpectedInformationLogCholesky,
    InformationKind::ResidualExpectedInformationLogPositive,
    InformationKind::FixedEffectExpectedFimAtLatentZero,
    InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
    InformationKind::VarianceComponentExpectedInformationLogCholesky,
    InformationKind::MonteCarloExpectedFim,
    InformationKind::CompleteDataLouis,
];

impl InformationKind {
    /// Where this information is evaluated in the random effects.
    pub fn evaluated_at(&self) -> EvaluationPoint {
        use crate::linearization::LinearizationPoint;
        match self {
            Self::IndividualExpectedFimAtEtaZero
            | Self::EventTimeExpectedInformationAtEtaZero
            | Self::FixedEffectExpectedFimAtLatentZero
            | Self::FirstOrderFisherRao {
                linearization: LinearizationPoint::Zero,
                ..
            } => EvaluationPoint::Zero,
            Self::ConditionalGaussNewton
            | Self::PopulationObservedHessian
            | Self::SubjectScoreOuterProduct
            | Self::OmegaExpectedInformationLogCholesky
            | Self::ResidualExpectedInformationLogPositive
            | Self::PopulationConditionalNllObservedHessian
            | Self::PopulationLaplaceNllObservedHessian
            | Self::PopulationAgqNllObservedHessian { .. }
            | Self::PopulationMixtureLaplaceNllObservedHessian
            | Self::PopulationMixtureAgqNllObservedHessian { .. }
            | Self::PopulationExpectedCurvatureNllObservedHessian
            | Self::FixedEffectConditionalGaussNewtonLatentModes
            | Self::VarianceComponentExpectedInformationLogCholesky
            | Self::FirstOrderFisherRao {
                linearization: LinearizationPoint::ConditionalMode,
                ..
            } => EvaluationPoint::ConditionalMode,
            Self::MonteCarloExpectedFim
            | Self::LaplaceExpectedScoreInformation
            | Self::PriorMomentGaussianFisherRao { .. }
            | Self::CompleteDataLouis => EvaluationPoint::Draws,
        }
    }
}

/// The requested kinds that `model` has on the records of `population`, in [`REQUESTED_KINDS`]' order.
pub fn served_kinds(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Vec<InformationKind> {
    REQUESTED_KINDS
        .into_iter()
        .filter(|kind| require_kind_support(*kind, model, population).is_ok())
        .collect()
}

/// Refuses `kind` by name where `model` has no such information on the records of `population`,
/// saying why.
pub fn require_kind_support(
    kind: InformationKind,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<()> {
    let name = kind_label(kind);
    let name = name.as_str();
    match kind {
        InformationKind::IndividualExpectedFimAtEtaZero
        | InformationKind::ConditionalGaussNewton
        | InformationKind::OmegaExpectedInformationLogCholesky
        | InformationKind::ResidualExpectedInformationLogPositive => {
            single_level(model, name)?;
            mantra_engine::reject_frem_covariate_density(model, name)?;
            model.require_expected_information(name)
        }
        InformationKind::EventTimeExpectedInformationAtEtaZero => {
            single_level(model, name)?;
            mantra_engine::reject_frem_covariate_density(model, name)?;
            crate::event_time_information::require_event_time(model)?;
            for (index, endpoint) in model.endpoints.iter().enumerate() {
                if endpoint.time_to_event.is_none() {
                    model.require_endpoint_expected_information(index, name)?;
                }
            }
            Ok(())
        }
        InformationKind::PopulationObservedHessian | InformationKind::SubjectScoreOuterProduct => {
            single_level(model, name)?;
            model.reject_residual_relations(name)
        }
        InformationKind::PopulationLaplaceNllObservedHessian
        | InformationKind::PopulationAgqNllObservedHessian { .. } => single_level(model, name),
        InformationKind::PopulationConditionalNllObservedHessian => {
            single_level(model, name)?;
            mantra_engine::reject_frem_covariate_density(model, name)
        }
        InformationKind::MonteCarloExpectedFim => {
            single_level(model, name)?;
            mantra_engine::reject_frem_covariate_density(model, name)?;
            if model.process_noise().is_some() {
                return Err(MantraError::Unsupported(format!(
                    "{name} scores simulated subjects, and it draws no path of the process noise: a \
                     subject simulated without one is not a draw of this model"
                )));
            }
            if model.model_events.schedule_moves() {
                return Err(MantraError::Unsupported(format!(
                    "{name} averages the squared score of simulated subjects, and with a \
                     model-triggered event at a time the parameters move, a subject's density jumps \
                     where the event crosses a record: a simulated subject's mode search can end on \
                     the wrong side of the jump, where the score is the square of a residual no \
                     draw has, and a few such draws are the average"
                )));
            }
            Ok(())
        }
        InformationKind::PopulationExpectedCurvatureNllObservedHessian => {
            mantra_engine::expected_curvature::reject_expected_curvature_scope(
                model,
                &mantra_model::RuntimePolicy::default(),
                name,
            )?;
            let censored = population
                .subjects
                .iter()
                .flat_map(|subject| &subject.events)
                .filter(|record| {
                    matches!(
                        record.event,
                        EventKind::CensoredObservation { .. }
                            | EventKind::AggregateObservation { value: None, .. }
                    )
                })
                .count();
            if censored > 0 {
                return Err(MantraError::Unsupported(format!(
                    "{name} reads the expected information of a recorded value, and {censored} \
                     records are censored: what a limit reports has another information (issue #222)"
                )));
            }
            Ok(())
        }
        InformationKind::PopulationMixtureLaplaceNllObservedHessian
        | InformationKind::PopulationMixtureAgqNllObservedHessian { .. } => {
            if model.population_mixture.is_none() {
                return Err(MantraError::Unsupported(format!(
                    "{name} is the information of a mixture of classes, and this model declares no \
                     population_mixture"
                )));
            }
            Ok(())
        }
        InformationKind::FixedEffectExpectedFimAtLatentZero
        | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
        | InformationKind::VarianceComponentExpectedInformationLogCholesky => {
            if model.occasion_block.is_none() && model.group_chain.is_empty() {
                return Err(MantraError::Unsupported(format!(
                    "{name} is the information of a model with occasion- or group-level random \
                     effects, and this one has neither"
                )));
            }
            mantra_engine::latent_structure(model, name)?;
            mantra_engine::reject_residual_effect_bindings(model, name)?;
            mantra_engine::reject_population_mixture_for_information(model, name)?;
            model.require_expected_information(name)
        }
        InformationKind::CompleteDataLouis => {
            crate::louis::require_louis_scope(model)?;
            louis_moves_no_jump(model, name)
        }
        InformationKind::LaplaceExpectedScoreInformation
        | InformationKind::FirstOrderFisherRao { .. }
        | InformationKind::PriorMomentGaussianFisherRao { .. } => {
            single_level(model, name)?;
            mantra_engine::reject_frem_covariate_density(model, name)
        }
    }
}

/// Louis' identity averages derivatives of the density given the latent variable. An event whose
/// time moves makes that density jump, and the average leaves out a jump that moves with the
/// parameter: a mu-referenced parameter moves none, because the individual parameter is held.
fn louis_moves_no_jump(model: &ExecutableModelPlan, name: &str) -> Result<()> {
    if !model.model_events.schedule_moves() {
        return Ok(());
    }
    let moving: Vec<String> = model
        .free_fixed_parameter_ids()
        .into_iter()
        .filter(|id| model.mu_reference.of_population(id).is_none())
        .map(|id| id.0)
        .collect();
    if moving.is_empty() {
        return Ok(());
    }
    Err(MantraError::Unsupported(format!(
        "{name} has no value for {} on a model with model-triggered events: the density given the \
         individual parameters jumps where an event crosses a record, and the average over draws \
         leaves out the jumps that move with a parameter that has no random effect of its own",
        moving.join(", ")
    )))
}

/// The scope of an operator that takes the subjects as independent, with one vector of effects each.
fn single_level(model: &ExecutableModelPlan, name: &str) -> Result<()> {
    mantra_engine::reject_occasion_level_random_effects(model, name)?;
    mantra_engine::reject_group_level_random_effects(model, name)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(model, name)?;
    mantra_engine::reject_population_mixture_for_information(model, name)
}

/// The kind as a document and a request spell it.
pub fn kind_label(kind: InformationKind) -> String {
    match serde_json::to_value(kind) {
        Ok(serde_json::Value::String(name)) => name,
        Ok(declared) => declared.to_string(),
        Err(_) => format!("{kind:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn plan(model: &Value) -> ExecutableModelPlan {
        mantra_model::load_model_package(&serde_json::to_vec(model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn read(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    /// No record: what the model alone decides.
    fn no_records() -> SegmentedPopulation {
        SegmentedPopulation {
            subjects: Vec::new(),
            ..population(include_str!(
                "../../../fixtures/one_compartment_oral.events.json"
            ))
        }
    }

    fn population(events: &str) -> SegmentedPopulation {
        let document = mantra_data::load_event_document(events.as_bytes())
            .unwrap()
            .document;
        mantra_data::compile_event_document(&document).unwrap()
    }

    fn served(model: &Value) -> Vec<String> {
        served_kinds(&plan(model), &no_records())
            .into_iter()
            .map(kind_label)
            .collect()
    }

    const ORAL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
    const RESCUE: &str =
        include_str!("../../../validation/model_events/fixtures/rescue.model.json");

    /// The kinds listed for each structure are the ones a user can run on it
    /// (`diagnostics_capabilities` in `mantra-cli` runs them).
    #[test]
    fn a_model_is_served_by_the_kinds_its_structure_defines() {
        let ordinary = served(&read(ORAL));
        assert!(ordinary.contains(&"individual_expected_fim_at_eta_zero".into()));
        assert!(ordinary.contains(&"complete_data_louis".into()));
        assert!(!ordinary.iter().any(|kind| kind.contains("mixture")));
        assert!(!ordinary.contains(&"variance_component_expected_information_log_cholesky".into()));
        assert!(!ordinary.contains(&"event_time_expected_information_at_eta_zero".into()));

        let mixture = read(include_str!(
            "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
        ));
        assert_eq!(
            served(&mixture),
            ["population_mixture_laplace_nll_observed_hessian"]
        );

        for structured in [
            include_str!("../../../fixtures/one_compartment_oral_iov_formulation.model.json"),
            include_str!("../../../fixtures/one_compartment_iv_bolus_group_only.model.json"),
        ] {
            assert_eq!(
                served(&read(structured)),
                [
                    "fixed_effect_expected_fim_at_latent_zero",
                    "fixed_effect_conditional_gauss_newton_latent_modes",
                    "variance_component_expected_information_log_cholesky",
                ]
            );
        }

        let chain = served(&read(include_str!(
            "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
        )));
        assert!(chain.contains(&"monte_carlo_expected_fim".into()));
        assert!(!chain.contains(&"conditional_gauss_newton".into()));

        let frem = served(&read(include_str!(
            "../../../fixtures/frem/one_compartment_oral_frem.model.json"
        )));
        assert!(frem.contains(&"population_observed_hessian".into()));
        assert!(!frem.contains(&"monte_carlo_expected_fim".into()));

        let event_time = served(&read(include_str!(
            "../../../examples/models/joint-pk-tte-alectinib/model.json"
        )));
        assert!(event_time.contains(&"event_time_expected_information_at_eta_zero".into()));
    }

    /// Issue #512: each is refused before a subject is evaluated, and offered to nobody.
    #[test]
    fn what_the_records_or_the_law_leave_undefined_is_not_offered() {
        let curvature = InformationKind::PopulationExpectedCurvatureNllObservedHessian;
        let oral = plan(&read(ORAL));
        require_kind_support(curvature, &oral, &no_records()).unwrap();
        let censored = population(include_str!(
            "../../../fixtures/one_compartment_oral.events.json"
        ));
        let refused = require_kind_support(curvature, &oral, &censored).unwrap_err();
        assert!(
            refused.to_string().contains("1 records are censored"),
            "{refused}"
        );
        assert!(!served_kinds(&oral, &censored).contains(&curvature));

        let noise = served(&read(include_str!(
            "../../../validation/differential_classes/slices/sde/oral_process_noise.model.json"
        )));
        assert!(!noise.contains(&"monte_carlo_expected_fim".into()));
        assert!(noise.contains(&"population_laplace_nll_observed_hessian".into()));

        let related = served(&read(include_str!(
            "../../../examples/models/hmm-fev1-arm-split/model.json"
        )));
        assert!(!related.contains(&"population_observed_hessian".into()));
        assert!(!related.contains(&"subject_score_outer_product".into()));
        assert!(related.contains(&"population_laplace_nll_observed_hessian".into()));
    }

    /// The Monte Carlo average of the rescue fixture was 4e5 where the same model with no rule
    /// gives 14: the draws whose mode search ended on the wrong side of the event.
    #[test]
    fn an_average_over_draws_is_refused_where_an_event_moves_a_jump() {
        let moving = read(RESCUE);
        let kind = InformationKind::MonteCarloExpectedFim;
        let refused = require_kind_support(kind, &plan(&moving), &no_records()).unwrap_err();
        assert!(
            refused.to_string().contains("crosses a record"),
            "{refused}"
        );
        // Both parameters have a random effect of their own.
        let louis = InformationKind::CompleteDataLouis;
        require_kind_support(louis, &plan(&moving), &no_records()).unwrap();

        let mut at_a_number = moving.clone();
        at_a_number["scientific_model"]["model_events"][0]["events"][0]["delay"] =
            json!({"source": "literal", "value": 6.0});
        require_kind_support(kind, &plan(&at_a_number), &no_records()).unwrap();

        let mut fixed_effect = moving;
        let individual = &mut fixed_effect["scientific_model"]["individual_parameters"][1];
        individual["expression"] = json!({"op": "fixed", "id": "TRES"});
        let block = &mut fixed_effect["scientific_model"]["random_effects"][0];
        block["effects"] = json!(["ETA_K"]);
        block["covariance"] = json!([[0.09]]);
        let refused = require_kind_support(louis, &plan(&fixed_effect), &no_records()).unwrap_err();
        assert!(refused.to_string().contains("TRES"), "{refused}");
    }

    #[test]
    fn every_requested_kind_says_where_it_is_evaluated() {
        let at = |point| {
            REQUESTED_KINDS
                .iter()
                .filter(|kind| kind.evaluated_at() == point)
                .count()
        };
        assert_eq!(
            (
                at(EvaluationPoint::Zero),
                at(EvaluationPoint::ConditionalMode),
                at(EvaluationPoint::Draws)
            ),
            (3, 11, 2)
        );
        let quadrature = InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension: std::num::NonZeroUsize::new(3).unwrap(),
            grid_factor: Default::default(),
            anchor: Default::default(),
        };
        assert!(kind_label(quadrature).contains("population_agq"));
        // The laws no `--kind` names are single-level ones.
        let occasions = plan(&read(include_str!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        )));
        let ordinary = plan(&read(ORAL));
        let score = InformationKind::LaplaceExpectedScoreInformation;
        assert!(require_kind_support(score, &occasions, &no_records()).is_err());
        assert!(require_kind_support(score, &ordinary, &no_records()).is_ok());
    }
}
