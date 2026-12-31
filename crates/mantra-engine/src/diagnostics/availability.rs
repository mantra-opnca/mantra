//! What of the report a model defines (issue #512): read once from the compiled plan, never from a
//! failure, and said in the report rather than taking the rest of it away.

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};

use super::sections::{DiagnosticsSection, UnavailableSection};
use super::DiagnosticsConfig;

/// Which of a plan's records have which residuals.
pub(super) struct Availability {
    /// By endpoint: whether its records are scored one by one given the random effects, so each
    /// has the residuals of a record. The others are scored with their subject.
    pub scored_alone: Vec<bool>,
    /// Whether some endpoint is scored by a hidden chain.
    pub hidden_chain: bool,
    /// The endpoints scored by their distance to the curve.
    pub geometric: Vec<usize>,
    /// By endpoint: whether its records are event times.
    event_time: Vec<bool>,
    /// Whether the plan's records depend on each other through process noise.
    process_noise: bool,
    /// Whether `decode` and `geometric-residuals`, which read one single-level plan's subjects at
    /// one mode each, take the plan.
    own_command: bool,
}

const DECODE: &str = "mantra decode MODEL EVENTS";
const GEOMETRIC: &str = "mantra geometric-residuals MODEL EVENTS REQUEST";
const CLASSIFY: &str = "mantra classify MODEL EVENTS";
const EVENT_CHECK: &str = "mantra vpc MODEL EVENTS --simulation SIMULATION --request REQUEST";

const BY_CHAIN: &str = "the endpoint is scored by a hidden chain, whose records are not \
independent given the random effects: a record's law depends on the state probabilities, which the \
subject's other records inform, so it has no residual against one prediction; `hidden_chains` \
gives its forward pseudo-residual and state probabilities";

const BY_DISTANCE: &str = "the endpoint is scored by the shortest distance to the whole predicted \
curve, so a vertical residual over a standard deviation is not this law's; `geometric_distance` \
gives each record's distance and probability transform";

const BY_EVENT_TIME: &str =
    "the endpoint's observation is the time of an event and its prediction \
the hazard at that time, so their difference is no residual and the record's law is that of the \
whole hazard before it, not of a value at its time; a survival or event-process check compares the \
event times with simulated ones";

const BY_FILTER: &str = "the model has process noise, so a subject's records are not independent \
given its random effects and have no residual against one prediction; `innovations` gives each \
record's standardized one-step prediction error";

const BY_CLASS: &str = "a subject's class is not observed, so it has one estimate and one set of \
residuals in each class it can belong to and none of its own; `mixture` gives the posterior class \
probabilities and each class's report";

const BY_OCCASION: &str =
    "an individual parameter with an occasion-level effect has a value in each \
occasion and none for the subject; `kappa_shrinkage` gives the effects of each occasion beside the \
subject's own in `subjects`";

const JOINT_INFORMATION: &str = "it is summed over a subject's records from the information each \
has through the prediction at its own time, and an endpoint of this model is not scored by that \
prediction";

impl Availability {
    pub(super) fn of(model: &ExecutableModelPlan) -> Self {
        let geometric: Vec<usize> = (0..model.endpoints.len())
            .filter(|&index| {
                mantra_model::geometric_distance::of(&model.endpoints[index].residual).is_some()
            })
            .collect();
        let event_time: Vec<bool> = model
            .endpoints
            .iter()
            .map(|endpoint| endpoint.time_to_event.is_some())
            .collect();
        Self {
            scored_alone: model
                .endpoints
                .iter()
                .zip(&event_time)
                .map(|(endpoint, &event)| {
                    !event && !crate::hidden_markov::is_subject_scored(&endpoint.residual)
                })
                .collect(),
            event_time,
            hidden_chain: model
                .endpoints
                .iter()
                .any(|endpoint| crate::hidden_markov::is_hidden_markov(&endpoint.residual)),
            geometric,
            process_noise: crate::sde_kalman::applies(model),
            own_command: model.population_mixture.is_none()
                && model.frem().is_none()
                && model.model_events.is_empty()
                && model.occasion_block.is_none()
                && model.group_chain.is_empty(),
        }
    }

    pub(super) fn every_record_is_scored_alone(&self) -> bool {
        !self.process_noise && self.scored_alone.iter().all(|&alone| alone)
    }

    /// Whether any record of the model has the residuals of a record.
    fn some_record_is_scored_alone(&self) -> bool {
        !self.process_noise && self.scored_alone.iter().any(|&alone| alone)
    }

    /// Why endpoint `index` has no residual of a record.
    fn reason(&self, index: usize) -> (&'static str, Option<&'static str>) {
        let (reason, command) = if self.geometric.contains(&index) {
            (BY_DISTANCE, GEOMETRIC)
        } else if self.event_time[index] {
            (BY_EVENT_TIME, EVENT_CHECK)
        } else {
            (BY_CHAIN, DECODE)
        };
        (reason, self.own_command.then_some(command))
    }

    /// An explicit request for what no record of the model has is an error, by name.
    pub(super) fn check_request(
        &self,
        model: &ExecutableModelPlan,
        config: &DiagnosticsConfig,
    ) -> Result<()> {
        if config.npde_replicates > 0 && !self.some_record_is_scored_alone() {
            let reason = if self.process_noise {
                BY_FILTER
            } else {
                self.reason(0).0
            };
            return Err(MantraError::Unsupported(format!(
                "npde_replicates asks for NPDE, which no record of this model has: {reason}. \
                 Without it the report gives every section the model defines"
            )));
        }
        if config.enable_shash == Some(true) && model.eta_dimension() == 0 {
            return Err(MantraError::Unsupported(
                "enable_shash asks for the shape of the random effects' estimates, and the model \
                 declares no random effect"
                    .into(),
            ));
        }
        Ok(())
    }

    /// What CWRES is linearized about, for the report's provenance.
    pub(super) fn cwres_linearization(&self, model: &ExecutableModelPlan) -> String {
        if !self.some_record_is_scored_alone() {
            return "not computed: see unavailable_sections".into();
        }
        let mut text =
            String::from("FOCE/Laplace first-order Jacobian around empirical Bayes mode eta_hat");
        if model.frem().is_some() {
            text.push_str(
                ", read at the mean of the effects given the subject's recorded covariates",
            );
        }
        if model.population_mixture.is_some() {
            text.push_str(", in the class the row belongs to");
        }
        if model.occasion_block.is_some() {
            text.push_str("; eta_hat holds the subject's effects and those of its occasions");
        }
        if !model.group_chain.is_empty() {
            text.push_str(
                "; eta_hat holds the effects of a group and of all its members, whose records are \
                 whitened together in member order, so that a residual is conditional on the \
                 group's earlier records",
            );
        }
        if !self.every_record_is_scored_alone() {
            text.push_str(
                "; the mode is every endpoint's, and V covers the records of the endpoints scored \
                 record by record",
            );
        }
        text
    }
}

/// Every section of the report `model` does not define, in one order.
pub(super) fn unavailable_sections(
    model: &ExecutableModelPlan,
    available: &Availability,
    ambiguous_class: bool,
    weighted_residuals: usize,
    npde_requested: bool,
) -> Vec<UnavailableSection> {
    use DiagnosticsSection::*;
    let mut out = Vec::new();
    let mut name = |sections: &[DiagnosticsSection],
                    endpoint: Option<&SemanticId>,
                    reason: &str,
                    command: Option<&str>| {
        out.extend(sections.iter().map(|&section| UnavailableSection {
            section,
            endpoint: endpoint.cloned(),
            reason: reason.into(),
            supported_command: command.map(str::to_string),
        }));
    };
    if model.eta_dimension() == 0 {
        name(
            &[EtaShrinkage, InformationDistance],
            None,
            "the model declares no random effect",
            None,
        );
    }
    let mut explained = false;
    if available.process_noise {
        name(
            &[
                Residuals,
                EpsilonShrinkage,
                Npde,
                InformationDistance,
                GeometricLeverage,
            ],
            None,
            BY_FILTER,
            None,
        );
        explained = true;
    } else if !available.every_record_is_scored_alone() {
        let several = model.endpoints.len() > 1;
        for (index, endpoint) in model.endpoints.iter().enumerate() {
            if available.scored_alone[index] {
                continue;
            }
            let (reason, command) = available.reason(index);
            let id = several.then_some(&endpoint.id);
            name(&[Residuals, EpsilonShrinkage], id, reason, command);
            if npde_requested {
                name(&[Npde], id, reason, command);
            }
        }
        name(
            &[InformationDistance, GeometricLeverage],
            None,
            JOINT_INFORMATION,
            None,
        );
        explained = !available.some_record_is_scored_alone();
    }
    if model.occasion_block.is_some() {
        name(&[IndividualParameters], None, BY_OCCASION, None);
    }
    if ambiguous_class {
        name(
            &[
                EtaShrinkage,
                EpsilonShrinkage,
                IndividualParameters,
                InformationDistance,
                GeometricLeverage,
                Residuals,
            ],
            None,
            BY_CLASS,
            Some(CLASSIFY),
        );
        explained = true;
    }
    if weighted_residuals == 0 && !explained {
        name(
            &[EpsilonShrinkage],
            None,
            "no observed record has an individually weighted residual",
            None,
        );
    }
    out
}
