//! Hidden-Markov likelihoods (issue #82, stage 7).
//!
//! A `hidden_markov_likelihood` endpoint likelihood has `K` named latent states. Each state scores a
//! record with its own emission: a library `distribution` or a `mixed_likelihood`, both bound to the
//! endpoint's prediction, residual parameters and constants exactly as they are on their own. The
//! initial state distribution and every row of the transition matrix are relative logits (as in
//! `mixed_likelihood`): exactly one target per row omits its `logit` and is the reference, so
//! `p_k = exp(logit_k) / sum_j exp(logit_j)` and no sum-to-one constraint is needed.
//!
//! The subject likelihood is the forward-algorithm marginal over state paths, evaluated by the
//! engine at subject level (it is not a sum of independent per-record terms). The chain advances one
//! step per *scored* record: a missing, excluded or censored record contributes neither an emission
//! nor a transition.

use super::mixed::{MixedComponent, MixedWeight};
use super::{DistributionFamily, ParameterBinding};
use crate::{
    CompiledHiddenMarkov, CompiledHiddenState, CompiledHmmLogit, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, ResidualError,
};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// What a hidden state emits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HiddenEmission {
    /// A library distribution, bound as for a `distribution` endpoint.
    Distribution {
        family: DistributionFamily,
        parameters: BTreeMap<String, ParameterBinding>,
    },
    /// A finite mixture (inflation, hurdle, CUB), bound as for a `mixed_likelihood` endpoint.
    MixedLikelihood { components: Vec<MixedComponent> },
}

/// One latent state and what it emits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenState {
    pub id: SemanticId,
    pub emission: HiddenEmission,
}

/// The relative logit of moving to (or starting in) `state`; the reference target omits it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenTarget {
    pub state: SemanticId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit: Option<MixedWeight>,
}

/// The distribution of the next state given the current state `from`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenTransitionRow {
    pub from: SemanticId,
    pub to: Vec<HiddenTarget>,
}

fn structure_error(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("hidden_markov_likelihood: {}", message.into()))
}

/// The plain endpoint likelihood a state's emission is scored and simulated as.
pub fn emission_likelihood(emission: &HiddenEmission) -> ObservationLikelihood {
    match emission {
        HiddenEmission::Distribution { family, parameters } => {
            ObservationLikelihood::Distribution {
                family: *family,
                parameters: parameters.clone(),
            }
        }
        HiddenEmission::MixedLikelihood { components } => ObservationLikelihood::MixedLikelihood {
            components: components.clone(),
        },
    }
}

fn logit_ids<'a>(targets: impl IntoIterator<Item = &'a HiddenTarget>) -> Vec<SemanticId> {
    targets
        .into_iter()
        .filter_map(|target| match &target.logit {
            Some(MixedWeight::Residual { id }) => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// The residual parameter ids in the order residual coordinates are laid out: each state's emission
/// ids in state order (a parameter shared between states, such as a common `sigma`, is one
/// coordinate), then the initial-distribution logits, then each transition row's logits.
pub fn residual_ids(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
) -> Vec<SemanticId> {
    let mut ids: Vec<SemanticId> = Vec::new();
    let mut push = |id: SemanticId| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    for state in states {
        for id in crate::likelihood_residual_parameter_ids(&emission_likelihood(&state.emission)) {
            push(id);
        }
    }
    for id in logit_ids(initial) {
        push(id);
    }
    for row in transitions {
        for id in logit_ids(&row.to) {
            push(id);
        }
    }
    ids
}

fn all_targets<'a>(
    initial: &'a [HiddenTarget],
    transitions: &'a [HiddenTransitionRow],
) -> impl Iterator<Item = &'a HiddenTarget> {
    initial
        .iter()
        .chain(transitions.iter().flat_map(|row| row.to.iter()))
}

/// Structure that needs no model parameters: state ids, one reference per distribution, every
/// state named exactly once, no `lagged` bindings, discrete/continuous consistency.
pub fn check_structure(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
) -> Result<()> {
    if states.len() < 2 {
        return Err(structure_error(
            "needs at least two states; with one it is a plain `distribution`",
        ));
    }
    let mut names = BTreeSet::new();
    for state in states {
        if !names.insert(state.id.clone()) {
            return Err(structure_error(format!(
                "state id {} is declared twice",
                state.id.0
            )));
        }
        if let HiddenEmission::Distribution { parameters, .. } = &state.emission {
            if super::has_lagged_binding(parameters) {
                return Err(structure_error(
                    "a `lagged` binding is legal only inside an `observed_lag_likelihood` transition",
                ));
            }
        }
    }
    let check_targets = |what: &str, targets: &[HiddenTarget]| -> Result<()> {
        let mut seen = BTreeSet::new();
        let mut references = 0;
        for target in targets {
            if !names.contains(&target.state) {
                return Err(structure_error(format!(
                    "{what} names undeclared state {}",
                    target.state.0
                )));
            }
            if !seen.insert(target.state.clone()) {
                return Err(structure_error(format!(
                    "{what} names state {} twice",
                    target.state.0
                )));
            }
            match &target.logit {
                None => references += 1,
                Some(MixedWeight::LinearInPrediction { .. }) => {
                    return Err(structure_error(format!(
                        "{what}: a state logit cannot depend on the prediction (use a `residual` \
parameter or a `constant`)"
                    )));
                }
                Some(MixedWeight::Residual { .. } | MixedWeight::Constant { .. }) => {}
            }
        }
        if seen.len() != names.len() {
            return Err(structure_error(format!(
                "{what} must name every state exactly once ({} of {} given)",
                seen.len(),
                names.len()
            )));
        }
        if references != 1 {
            return Err(structure_error(format!(
                "{what} needs exactly one target without a `logit` (the reference), found {references}"
            )));
        }
        Ok(())
    };
    check_targets("the initial distribution", initial)?;
    let mut rows = BTreeSet::new();
    for row in transitions {
        if !names.contains(&row.from) {
            return Err(structure_error(format!(
                "transitions name undeclared state {}",
                row.from.0
            )));
        }
        if !rows.insert(row.from.clone()) {
            return Err(structure_error(format!(
                "state {} has two transition rows",
                row.from.0
            )));
        }
        check_targets(&format!("the transition row from {}", row.from.0), &row.to)?;
    }
    if rows.len() != names.len() {
        return Err(structure_error(
            "every state needs exactly one transition row",
        ));
    }
    // Emission discreteness must agree: an endpoint's observations are one kind.
    let discrete: BTreeSet<bool> = states
        .iter()
        .filter_map(|state| match &state.emission {
            HiddenEmission::Distribution { family, .. } => Some(family.is_discrete()),
            HiddenEmission::MixedLikelihood { components } => components.iter().find_map(|c| {
                if let MixedComponent::Distribution { family, .. } = c {
                    Some(family.is_discrete())
                } else {
                    None
                }
            }),
        })
        .collect();
    if discrete.len() > 1 {
        return Err(structure_error(
            "cannot mix discrete and continuous emissions across states: an endpoint's observations \
are one kind",
        ));
    }
    Ok(())
}

/// Checks every residual-bound coordinate exists with a compatible role and domain, and that no
/// logit coordinate is reused (a logit is one coordinate; sharing one across rows would silently
/// tie transition probabilities).
pub fn validate_residual_bindings(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    parameters: &[PopulationParameter],
) -> Result<()> {
    for state in states {
        match &state.emission {
            HiddenEmission::Distribution {
                family,
                parameters: bindings,
            } => super::validate_residual_bindings(*family, bindings, parameters)?,
            HiddenEmission::MixedLikelihood { components } => {
                super::mixed::validate_residual_bindings(components, parameters)?
            }
        }
    }
    let emission_ids: BTreeSet<SemanticId> = states
        .iter()
        .flat_map(|state| {
            crate::likelihood_residual_parameter_ids(&emission_likelihood(&state.emission))
        })
        .collect();
    let mut logit_seen = BTreeSet::new();
    for target in all_targets(initial, transitions) {
        let Some(MixedWeight::Residual { id }) = &target.logit else {
            continue;
        };
        if emission_ids.contains(id) {
            return Err(structure_error(format!(
                "parameter {} is both an emission parameter and a state logit",
                id.0
            )));
        }
        if !logit_seen.insert(id.clone()) {
            return Err(structure_error(format!(
                "logit parameter {} is used by more than one initial or transition target; each \
logit is its own coordinate",
                id.0
            )));
        }
        let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
            MantraError::Validation(format!(
                "hidden_markov_likelihood logit references undeclared parameter {}",
                id.0
            ))
        })?;
        if parameter.role != ParameterRole::Residual {
            return Err(structure_error(format!(
                "logit parameter {} must have role 'residual'",
                id.0
            )));
        }
        if parameter.domain != ParameterDomain::Real {
            return Err(structure_error(format!(
                "logit parameter {} is a relative logit on the whole real line and must declare \
domain 'real', not {:?}",
                id.0, parameter.domain
            )));
        }
    }
    Ok(())
}

fn compiled_logit(target: &HiddenTarget, ids: &[SemanticId]) -> CompiledHmmLogit {
    match &target.logit {
        None => CompiledHmmLogit::Constant(0.0),
        Some(MixedWeight::Constant { value }) => CompiledHmmLogit::Constant(*value),
        Some(MixedWeight::Residual { id }) => {
            CompiledHmmLogit::Residual(ids.iter().position(|i| i == id).expect("collected id"))
        }
        Some(MixedWeight::LinearInPrediction { .. }) => {
            unreachable!("rejected by check_structure")
        }
    }
}

/// What the compiler needs from a built hidden-Markov likelihood.
pub struct BuiltHiddenMarkov {
    pub compiled: CompiledHiddenMarkov,
    pub residual_ids: Vec<SemanticId>,
    pub uses_prediction: bool,
}

/// Compiles the states' emissions (each through the ordinary resolver of its own kind, so values,
/// bindings and samplers are exactly those of the stand-alone likelihood) and the logit tables.
pub fn build(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    parameters: &BTreeMap<SemanticId, f64>,
) -> Result<BuiltHiddenMarkov> {
    check_structure(states, initial, transitions)?;
    let ids = residual_ids(states, initial, transitions);
    let mut compiled_states = Vec::with_capacity(states.len());
    let mut uses_prediction = false;
    for state in states {
        let likelihood = emission_likelihood(&state.emission);
        uses_prediction |= match &state.emission {
            HiddenEmission::Distribution { family, parameters } => {
                super::build(*family, parameters)?.uses_prediction
            }
            HiddenEmission::MixedLikelihood { components } => {
                super::mixed::build(components)?.built.uses_prediction
            }
        };
        let ResidualError::Custom(emission) = crate::resolve_likelihood(&likelihood, parameters)?
        else {
            unreachable!("a library emission compiles to a custom likelihood");
        };
        compiled_states.push(CompiledHiddenState {
            id: state.id.clone(),
            emission: Box::new(*emission),
        });
    }
    // Tables are indexed by the declared state order, whatever order the wire lists them in.
    let index_of = |id: &SemanticId| states.iter().position(|s| s.id == *id).expect("checked");
    let order_row = |targets: &[HiddenTarget]| -> Vec<CompiledHmmLogit> {
        let mut row = vec![CompiledHmmLogit::Constant(0.0); states.len()];
        for target in targets {
            row[index_of(&target.state)] = compiled_logit(target, &ids);
        }
        row
    };
    let mut table = vec![Vec::new(); states.len()];
    for row in transitions {
        table[index_of(&row.from)] = order_row(&row.to);
    }
    Ok(BuiltHiddenMarkov {
        compiled: CompiledHiddenMarkov {
            states: compiled_states,
            initial: order_row(initial),
            transition: table,
        },
        residual_ids: ids,
        uses_prediction,
    })
}
