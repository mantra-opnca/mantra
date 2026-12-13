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

use super::mixed::MixedComponent;
use super::{DistributionFamily, LagTransform, ParameterBinding, TermCoefficient};
use crate::{
    CompiledHiddenMarkov, CompiledHiddenState, CompiledHmmGapTerm, CompiledHmmLogit,
    CompiledLagCoefficient, Expression, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, ResidualError,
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

/// A term `coefficient * g(dt)` added to a transition logit, where `dt` is the time from the previous
/// scored record of the chain to this one and `g` is `identity`, `log` or `log1p`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GapTerm {
    #[serde(default)]
    pub transform: LagTransform,
    pub coefficient: TermCoefficient,
}

/// A state logit (issue #385): a `residual` coordinate of the chain, a `constant`, or an
/// `expression` over population parameters, individual parameters (and so random effects) and
/// time-invariant covariates, evaluated once per subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HiddenLogit {
    /// A fitted `role: residual` parameter with a `real` domain, used directly as the logit.
    Residual { id: SemanticId },
    /// A fixed logit.
    Constant { value: f64 },
    /// A subject-level expression. It may read `fixed` (structural-role parameters),
    /// `individual`, subject-level `random_effect` and `covariate` leaves; a covariate must be
    /// time-invariant within each subject.
    Expression(Expression),
}

/// The relative logit of moving to (or starting in) `state`; the reference target omits it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenTarget {
    pub state: SemanticId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit: Option<HiddenLogit>,
    /// Gap-dependent terms of a *transition* logit: `logit + sum coefficient * g(dt)`. Legal only on a
    /// transition target that carries a `logit` (never the reference, whose logit is the fixed zero the
    /// others are relative to, and never the initial distribution, which has no gap).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gap_terms: Vec<GapTerm>,
}

/// The distribution of the next state given the current state `from`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenTransitionRow {
    pub from: SemanticId,
    pub to: Vec<HiddenTarget>,
}

/// One row of the continuous-time generator matrix `Q` (issue #82, stage 8f): the non-negative
/// rates out of `from`. `Q`'s diagonal entry for `from` (`-sum` of these rates) is derived, never
/// declared, so a row always sums to zero by construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenGeneratorRow {
    pub from: SemanticId,
    pub to: Vec<HiddenGeneratorTarget>,
}

/// The non-negative instantaneous rate of moving directly from the row's `from` state to `state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenGeneratorTarget {
    pub state: SemanticId,
    pub rate: TermCoefficient,
}

/// A hidden chain shared by several endpoints (issue #386): `scientific_model.hidden_markov_chains`.
/// Each member endpoint's likelihood is `hidden_markov_member`, naming the chain and giving every
/// state's emission for that endpoint. A *visit* is the scored records of the members at one time:
/// the chain takes one step per visit, and a state's emission at a visit is the product of the
/// present members' emissions (a member absent from a visit contributes no factor), times a
/// declared within-state correlation of two normal members where both are present. The chain owns
/// its logit, rate and correlation parameters: their residual coordinates follow every
/// endpoint's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenMarkovChain {
    pub id: SemanticId,
    /// The latent states, in the order every table and report lists them.
    pub states: Vec<SemanticId>,
    pub initial: Vec<HiddenTarget>,
    /// Discrete-step relative-logit transitions; exactly one of `transitions` and
    /// `transition_rates` is non-empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<HiddenTransitionRow>,
    /// Continuous-time generator rates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transition_rates: Vec<HiddenGeneratorRow>,
    /// Within-state correlations of two members' normal emissions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub correlations: Vec<HiddenCorrelation>,
}

/// What one member endpoint emits in one state of its chain (issue #386).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenMemberEmission {
    pub state: SemanticId,
    pub emission: HiddenEmission,
}

/// The correlation of two members' emissions within the states it names (issue #386). Both
/// members' emissions in each named state must be `distribution` emissions of family `normal`;
/// at a visit where both are observed their joint density is the bivariate normal with that
/// correlation. A state not named has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenCorrelation {
    /// Two member endpoints of the chain.
    pub members: Vec<SemanticId>,
    pub states: Vec<HiddenStateCorrelation>,
}

/// The correlation within one state: a `residual` parameter whose domain lies within `[-1, 1]`
/// (`bounded`), or a constant strictly between -1 and 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenStateCorrelation {
    pub state: SemanticId,
    pub rho: TermCoefficient,
}

fn chain_error(chain: &SemanticId, message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!(
        "hidden_markov_chains {}: {}",
        chain.0,
        message.into()
    ))
}

/// A member's emissions as states in the chain's state order (issue #386): every chain state named
/// exactly once, no other.
pub fn member_states(
    endpoint: &SemanticId,
    chain: &HiddenMarkovChain,
    emissions: &[HiddenMemberEmission],
) -> Result<Vec<HiddenState>> {
    let mut seen = BTreeSet::new();
    for emission in emissions {
        if !chain.states.contains(&emission.state) {
            return Err(chain_error(
                &chain.id,
                format!(
                    "member endpoint {} gives an emission for state {}, which the chain does not declare",
                    endpoint.0, emission.state.0
                ),
            ));
        }
        if !seen.insert(emission.state.clone()) {
            return Err(chain_error(
                &chain.id,
                format!(
                    "member endpoint {} gives two emissions for state {}",
                    endpoint.0, emission.state.0
                ),
            ));
        }
    }
    chain
        .states
        .iter()
        .map(|state| {
            emissions
                .iter()
                .find(|e| e.state == *state)
                .map(|e| HiddenState {
                    id: state.clone(),
                    emission: e.emission.clone(),
                })
                .ok_or_else(|| {
                    chain_error(
                        &chain.id,
                        format!(
                            "member endpoint {} gives no emission for state {}",
                            endpoint.0, state.0
                        ),
                    )
                })
        })
        .collect()
}

/// The residual parameters a member endpoint owns: its emissions', in declared order.
pub fn member_residual_ids(emissions: &[HiddenMemberEmission]) -> Vec<SemanticId> {
    let mut ids: Vec<SemanticId> = Vec::new();
    for emission in emissions {
        for id in crate::likelihood_residual_parameter_ids(&emission_likelihood(&emission.emission))
        {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

/// The residual parameters a shared chain owns (issue #386), in the order its coordinates are
/// laid out: the initial logits, each transition row's logits and gap coefficients (or each
/// generator row's rates), then each correlation's `rho` parameters.
pub fn chain_residual_ids(chain: &HiddenMarkovChain) -> Vec<SemanticId> {
    let mut ids = residual_ids(
        &[],
        &chain.initial,
        &chain.transitions,
        &chain.transition_rates,
    );
    for correlation in &chain.correlations {
        for state in &correlation.states {
            if let TermCoefficient::Residual { id } = &state.rho {
                if !ids.contains(id) {
                    ids.push(id.clone());
                }
            }
        }
    }
    ids
}

/// Structure of a shared chain that needs no parameter values (issue #386): its states and
/// tables, as a single-endpoint chain's are checked, and each correlation's members and states.
/// The members' emissions are checked with their endpoints.
pub fn check_chain(chain: &HiddenMarkovChain) -> Result<()> {
    let states: Vec<HiddenState> = chain
        .states
        .iter()
        .map(|id| HiddenState {
            id: id.clone(),
            emission: HiddenEmission::MixedLikelihood {
                components: Vec::new(),
            },
        })
        .collect();
    check_tables(
        &states,
        &chain.initial,
        &chain.transitions,
        &chain.transition_rates,
    )
    .map_err(|error| chain_error(&chain.id, error.to_string()))?;
    let mut pairs = BTreeSet::new();
    for correlation in &chain.correlations {
        let [a, b] = correlation.members.as_slice() else {
            return Err(chain_error(
                &chain.id,
                format!(
                    "a correlation names {} members; it relates exactly two",
                    correlation.members.len()
                ),
            ));
        };
        if a == b {
            return Err(chain_error(
                &chain.id,
                format!("a correlation names member {} twice", a.0),
            ));
        }
        let pair = if a < b {
            (a.clone(), b.clone())
        } else {
            (b.clone(), a.clone())
        };
        if !pairs.insert(pair) {
            return Err(chain_error(
                &chain.id,
                format!("members {} and {} have two correlations", a.0, b.0),
            ));
        }
        let mut seen = BTreeSet::new();
        for state in &correlation.states {
            if !chain.states.contains(&state.state) {
                return Err(chain_error(
                    &chain.id,
                    format!("a correlation names undeclared state {}", state.state.0),
                ));
            }
            if !seen.insert(state.state.clone()) {
                return Err(chain_error(
                    &chain.id,
                    format!("a correlation names state {} twice", state.state.0),
                ));
            }
            if let TermCoefficient::Constant { value } = state.rho {
                if !(value > -1.0 && value < 1.0) {
                    return Err(chain_error(
                        &chain.id,
                        format!(
                            "the correlation in state {} is {value}; it must lie strictly between -1 and 1",
                            state.state.0
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Checks a shared chain's own residual coordinates against the parameter table (issue #386): its
/// logits and rates as a single-endpoint chain's, and each `rho` a residual-role parameter whose
/// declared domain lies within `[-1, 1]`, used once.
pub fn validate_chain_bindings(
    chain: &HiddenMarkovChain,
    parameters: &[PopulationParameter],
) -> Result<()> {
    validate_residual_bindings(
        &[],
        &chain.initial,
        &chain.transitions,
        &chain.transition_rates,
        parameters,
    )
    .map_err(|error| chain_error(&chain.id, error.to_string()))?;
    let logits: BTreeSet<SemanticId> = residual_ids(
        &[],
        &chain.initial,
        &chain.transitions,
        &chain.transition_rates,
    )
    .into_iter()
    .collect();
    let mut seen = BTreeSet::new();
    for correlation in &chain.correlations {
        for state in &correlation.states {
            let TermCoefficient::Residual { id } = &state.rho else {
                continue;
            };
            if logits.contains(id) || !seen.insert(id.clone()) {
                return Err(chain_error(
                    &chain.id,
                    format!("correlation parameter {} is used twice; each correlation is its own coordinate", id.0),
                ));
            }
            let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                chain_error(
                    &chain.id,
                    format!("correlation references undeclared parameter {}", id.0),
                )
            })?;
            if parameter.role != ParameterRole::Residual {
                return Err(chain_error(
                    &chain.id,
                    format!("correlation parameter {} must have role 'residual'", id.0),
                ));
            }
            let within = matches!(
                parameter.domain,
                ParameterDomain::Bounded { lower, upper } if lower >= -1.0 && upper <= 1.0
            );
            if !within {
                return Err(chain_error(
                    &chain.id,
                    format!(
                        "correlation parameter {} must declare a bounded domain within [-1, 1], not {:?}",
                        id.0, parameter.domain
                    ),
                ));
            }
        }
    }
    Ok(())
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
    let mut ids = Vec::new();
    for target in targets {
        if let Some(HiddenLogit::Residual { id }) = &target.logit {
            ids.push(id.clone());
        }
        for term in &target.gap_terms {
            if let TermCoefficient::Residual { id } = &term.coefficient {
                ids.push(id.clone());
            }
        }
    }
    ids
}

fn rate_ids<'a>(targets: impl IntoIterator<Item = &'a HiddenGeneratorTarget>) -> Vec<SemanticId> {
    let mut ids = Vec::new();
    for target in targets {
        if let TermCoefficient::Residual { id } = &target.rate {
            ids.push(id.clone());
        }
    }
    ids
}

/// The residual parameter ids in the order residual coordinates are laid out: each state's emission
/// ids in state order (a parameter shared between states, such as a common `sigma`, is one
/// coordinate), then the initial-distribution logits, then each transition row's logits (or, for a
/// continuous-time chain, each generator row's rates -- issue #82, stage 8f).
pub fn residual_ids(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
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
    for row in transition_rates {
        for id in rate_ids(&row.to) {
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
/// state named exactly once, no `lagged` bindings, discrete/continuous consistency, and (issue #82,
/// stage 8f) exactly one transition model declared.
pub fn check_structure(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
) -> Result<()> {
    check_tables(states, initial, transitions, transition_rates)?;
    check_emissions(states)
}

/// Each state's emission: no `lagged` binding, and discrete and continuous emissions not mixed.
pub fn check_emissions(states: &[HiddenState]) -> Result<()> {
    for state in states {
        if let HiddenEmission::Distribution { parameters, .. } = &state.emission {
            if super::has_lagged_binding(parameters) {
                return Err(structure_error(
                    "a `lagged` binding is legal only inside an `observed_lag_likelihood` transition",
                ));
            }
        }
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

/// The states' ids and the initial and transition tables, which need no emission.
fn check_tables(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
) -> Result<()> {
    if !transitions.is_empty() && !transition_rates.is_empty() {
        return Err(structure_error(
            "declares both `transitions` (discrete-step) and `transition_rates` \
(continuous-time); a chain uses exactly one transition model",
        ));
    }
    if transitions.is_empty() && transition_rates.is_empty() {
        return Err(structure_error(
            "declares neither `transitions` nor `transition_rates`; a chain needs exactly one \
transition model",
        ));
    }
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
                // A lowered logit reads its constant state (issue #385); an authored one is
                // checked before it is lowered.
                Some(HiddenLogit::Expression(Expression::State { id }))
                    if id.0.starts_with(crate::HIDDEN_MARKOV_LOGIT_PREFIX) => {}
                Some(HiddenLogit::Expression(expression)) => {
                    check_logit_expression(what, &target.state, expression)?
                }
                Some(HiddenLogit::Residual { .. } | HiddenLogit::Constant { .. }) => {}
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
    for target in initial {
        if !target.gap_terms.is_empty() {
            return Err(structure_error(
                "the initial distribution has no gap to depend on: `gap_terms` are legal only on transition targets",
            ));
        }
    }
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
        for target in &row.to {
            if !target.gap_terms.is_empty() && target.logit.is_none() {
                return Err(structure_error(format!(
                    "the transition {} -> {} is the row's reference (logit fixed at 0) and cannot carry `gap_terms`; put them on the other targets",
                    row.from.0, target.state.0
                )));
            }
        }
    }
    if !transitions.is_empty() && rows.len() != names.len() {
        return Err(structure_error(
            "every state needs exactly one transition row",
        ));
    }
    // Continuous-time generator rows (issue #82, stage 8f): unlike a discrete transition row, a
    // state may legitimately have no row at all (an absorbing state, no outward rate), so there is
    // no "every state needs a row" requirement here -- only that every row/target names a declared
    // state, no row or target is duplicated, a state cannot declare a rate to itself (the diagonal
    // is derived, never declared), and a constant rate is non-negative (a residual-bound rate's
    // domain is checked once model parameters are available, in `validate_residual_bindings`).
    let mut rate_rows = BTreeSet::new();
    for row in transition_rates {
        if !names.contains(&row.from) {
            return Err(structure_error(format!(
                "transition_rates names undeclared state {}",
                row.from.0
            )));
        }
        if !rate_rows.insert(row.from.clone()) {
            return Err(structure_error(format!(
                "state {} has two generator rows",
                row.from.0
            )));
        }
        let mut seen = BTreeSet::new();
        for target in &row.to {
            if !names.contains(&target.state) {
                return Err(structure_error(format!(
                    "the generator row from {} names undeclared state {}",
                    row.from.0, target.state.0
                )));
            }
            if target.state == row.from {
                return Err(structure_error(format!(
                    "the generator row from {} names itself as a target; the diagonal rate is \
derived (-sum of the row), never declared",
                    row.from.0
                )));
            }
            if !seen.insert(target.state.clone()) {
                return Err(structure_error(format!(
                    "the generator row from {} names state {} twice",
                    row.from.0, target.state.0
                )));
            }
            if let TermCoefficient::Constant { value } = &target.rate {
                if *value < 0.0 {
                    return Err(structure_error(format!(
                        "the rate {} -> {} is negative; a generator rate must be non-negative",
                        row.from.0, target.state.0
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Whether `domain` guarantees a non-negative value, as a continuous-time generator rate needs.
fn domain_admits_nonnegative(domain: &ParameterDomain) -> bool {
    matches!(
        domain,
        ParameterDomain::Positive | ParameterDomain::Nonnegative
    ) || matches!(domain, ParameterDomain::GreaterThan { lower } if *lower >= 0.0)
}

/// Checks every residual-bound coordinate exists with a compatible role and domain, and that no
/// logit coordinate is reused (a logit is one coordinate; sharing one across rows would silently
/// tie transition probabilities).
pub fn validate_residual_bindings(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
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
        let mut ids: Vec<(&SemanticId, &str)> = Vec::new();
        if let Some(HiddenLogit::Residual { id }) = &target.logit {
            ids.push((id, "logit"));
        }
        for term in &target.gap_terms {
            if let TermCoefficient::Residual { id } = &term.coefficient {
                ids.push((id, "gap coefficient"));
            }
        }
        for (id, what) in ids {
            if emission_ids.contains(id) {
                return Err(structure_error(format!(
                    "parameter {} is both an emission parameter and a state {what}",
                    id.0
                )));
            }
            if !logit_seen.insert(id.clone()) {
                return Err(structure_error(format!(
                    "{what} parameter {} is used by more than one initial or transition target; each \
logit and gap coefficient is its own coordinate",
                    id.0
                )));
            }
            let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                MantraError::Validation(format!(
                    "hidden_markov_likelihood {what} references undeclared parameter {}",
                    id.0
                ))
            })?;
            if parameter.role != ParameterRole::Residual {
                return Err(structure_error(format!(
                    "{what} parameter {} must have role 'residual'",
                    id.0
                )));
            }
            if parameter.domain != ParameterDomain::Real {
                return Err(structure_error(format!(
                    "{what} parameter {} is a real number and must declare domain 'real', not {:?}",
                    id.0, parameter.domain
                )));
            }
        }
    }
    let mut rate_seen = BTreeSet::new();
    for row in transition_rates {
        for target in &row.to {
            let TermCoefficient::Residual { id } = &target.rate else {
                continue;
            };
            if emission_ids.contains(id) {
                return Err(structure_error(format!(
                    "parameter {} is both an emission parameter and a generator rate",
                    id.0
                )));
            }
            if !rate_seen.insert(id.clone()) {
                return Err(structure_error(format!(
                    "rate parameter {} is used by more than one generator target; each rate is its \
own coordinate",
                    id.0
                )));
            }
            let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                MantraError::Validation(format!(
                    "hidden_markov_likelihood rate references undeclared parameter {}",
                    id.0
                ))
            })?;
            if parameter.role != ParameterRole::Residual {
                return Err(structure_error(format!(
                    "rate parameter {} must have role 'residual'",
                    id.0
                )));
            }
            if !domain_admits_nonnegative(&parameter.domain) {
                return Err(structure_error(format!(
                    "rate parameter {} must declare a domain that admits only non-negative values \
('positive', 'nonnegative', or 'greater_than' with lower >= 0), not {:?}",
                    id.0, parameter.domain
                )));
            }
        }
    }
    Ok(())
}

fn compiled_logit(
    target: &HiddenTarget,
    ids: &[SemanticId],
    reads: &[SemanticId],
) -> Result<CompiledHmmLogit> {
    Ok(match &target.logit {
        None => CompiledHmmLogit::Constant(0.0),
        Some(HiddenLogit::Constant { value }) => CompiledHmmLogit::Constant(*value),
        Some(HiddenLogit::Residual { id }) => {
            CompiledHmmLogit::Residual(ids.iter().position(|i| i == id).expect("collected id"))
        }
        // Desugared into a constant state of the generic_ode before the chain is built
        // (`ScientificModel::desugar_hidden_markov_logits`); `reads` is the chain's list of them.
        Some(HiddenLogit::Expression(Expression::State { id })) => {
            CompiledHmmLogit::State(reads.iter().position(|r| r == id).ok_or_else(|| {
                structure_error(format!("the logit state {} was not collected", id.0))
            })?)
        }
        Some(HiddenLogit::Expression(_)) => {
            return Err(structure_error(
                "an expression logit reached the chain's compiler without being desugared",
            ))
        }
    })
}

/// The data and record leaves an expression logit may not read (issue #385): a logit is one value
/// per subject, read before any record, so nothing a record or a time supplies has a value there.
const REFUSED_LOGIT_LEAVES: &[&str] = &[
    "prediction",
    "observation",
    "state",
    "lag",
    "has_lag",
    "dt",
    "summary",
    "has_summary",
    "record_value",
    "has_record_value",
    "time",
    "time_since",
    "time_until",
    "has_time_anchor",
    "nominal_time",
    "regimen_cycle_time",
    "phase",
    "calendar",
    "processed",
    "has_processed",
    "model_event_reached",
    "register",
    "lloq",
    "uloq",
    "assessed",
    "has_covariate_occurred",
    "mixture_class_equals",
    "mixture_select",
    "mixture_condition",
    "sigma",
];

fn collect_ops(value: &serde_json::Value, ops: &mut BTreeSet<String>) {
    match value {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::String(op)) = map.get("op") {
                ops.insert(op.clone());
            }
            map.values().for_each(|v| collect_ops(v, ops));
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| collect_ops(v, ops)),
        _ => {}
    }
}

/// Refuses an expression logit's leaves that have no subject-level value (issue #385).
pub(crate) fn check_logit_expression(
    what: &str,
    state: &SemanticId,
    expression: &Expression,
) -> Result<()> {
    let mut ops = BTreeSet::new();
    collect_ops(
        &serde_json::to_value(expression).map_err(|e| structure_error(e.to_string()))?,
        &mut ops,
    );
    if let Some(op) = REFUSED_LOGIT_LEAVES.iter().find(|op| ops.contains(**op)) {
        return Err(structure_error(format!(
            "{what}: the logit of {} reads `{op}`, which has no value for a subject-level logit \
(issue #385: a logit may read fixed, individual, random_effect and covariate leaves)",
            state.0
        )));
    }
    Ok(())
}

/// The expression logits of a chain in the order their constant states are laid out: the initial
/// distribution's, then each transition row's, in declared order (issue #385).
pub fn expression_logits<'a>(
    initial: &'a [HiddenTarget],
    transitions: &'a [HiddenTransitionRow],
) -> Vec<&'a Expression> {
    all_targets(initial, transitions)
        .filter_map(|target| match &target.logit {
            Some(HiddenLogit::Expression(expression)) => Some(expression),
            _ => None,
        })
        .collect()
}

/// The constant states an already desugared chain reads its expression logits from, in layout
/// order.
pub fn logit_state_reads(
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
) -> Vec<SemanticId> {
    expression_logits(initial, transitions)
        .into_iter()
        .filter_map(|expression| match expression {
            Expression::State { id } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// What the compiler needs from a built hidden-Markov likelihood.
pub struct BuiltHiddenMarkov {
    pub compiled: CompiledHiddenMarkov,
    pub residual_ids: Vec<SemanticId>,
    pub uses_prediction: bool,
}

/// Compiles each state's emission through the ordinary resolver of its own kind, so values,
/// bindings and samplers are exactly those of the stand-alone likelihood; returns them with
/// whether any reads the prediction.
pub fn build_states(
    states: &[HiddenState],
    parameters: &BTreeMap<SemanticId, f64>,
) -> Result<(Vec<CompiledHiddenState>, bool)> {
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
    Ok((compiled_states, uses_prediction))
}

/// A chain's compiled initial and transition tables, indexed by `states`' order.
pub struct ChainTables {
    pub initial: Vec<CompiledHmmLogit>,
    pub logit_states: Vec<SemanticId>,
    pub transition: Vec<Vec<CompiledHmmLogit>>,
    pub transition_gap: Vec<Vec<Vec<CompiledHmmGapTerm>>>,
    pub transition_rates: Vec<Vec<CompiledHmmLogit>>,
}

impl ChainTables {
    /// The compiled chain with these tables and `states`.
    pub fn with_states(self, states: Vec<CompiledHiddenState>) -> CompiledHiddenMarkov {
        CompiledHiddenMarkov {
            states,
            initial: self.initial,
            logit_states: self.logit_states,
            transition: self.transition,
            transition_gap: self.transition_gap,
            transition_rates: self.transition_rates,
        }
    }
}

/// Compiles the logit tables (or, for a continuous-time chain, the generator-rate table -- issue
/// #82, stage 8f) over `states`, with `ids` the residual coordinates they index.
pub fn build_tables(
    states: &[SemanticId],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
    ids: &[SemanticId],
) -> Result<ChainTables> {
    let reads = logit_state_reads(initial, transitions);
    // Tables are indexed by the declared state order, whatever order the wire lists them in.
    let index_of = |id: &SemanticId| states.iter().position(|s| s == id).expect("checked");
    let order_row = |targets: &[HiddenTarget]| -> Result<Vec<CompiledHmmLogit>> {
        let mut row = vec![CompiledHmmLogit::Constant(0.0); states.len()];
        for target in targets {
            row[index_of(&target.state)] = compiled_logit(target, ids, &reads)?;
        }
        Ok(row)
    };
    let mut table = vec![Vec::new(); states.len()];
    let mut gap_table = vec![vec![Vec::new(); states.len()]; states.len()];
    for row in transitions {
        table[index_of(&row.from)] = order_row(&row.to)?;
        for target in &row.to {
            gap_table[index_of(&row.from)][index_of(&target.state)] = target
                .gap_terms
                .iter()
                .map(|term| CompiledHmmGapTerm {
                    transform: term.transform,
                    coefficient: match &term.coefficient {
                        TermCoefficient::Residual { id } => CompiledLagCoefficient::Residual(
                            ids.iter().position(|i| i == id).expect("collected id"),
                        ),
                        TermCoefficient::Constant { value } => {
                            CompiledLagCoefficient::Constant(*value)
                        }
                    },
                })
                .collect();
        }
    }
    // `CompiledHiddenMarkov::is_continuous_time` reads emptiness of the whole table as the mode
    // switch, so this stays exactly empty in discrete mode (transition_rates.is_empty()). In
    // continuous-time mode, unlike `table` (every state structurally has exactly one discrete
    // transition row), a state may have no generator row at all (an absorbing state) -- each row
    // defaults to all-zero rates, not empty, so every state has a full-width row regardless.
    let mut rate_table = if transition_rates.is_empty() {
        Vec::new()
    } else {
        vec![vec![CompiledHmmLogit::Constant(0.0); states.len()]; states.len()]
    };
    for row in transition_rates {
        let mut compiled_row = vec![CompiledHmmLogit::Constant(0.0); states.len()];
        for target in &row.to {
            compiled_row[index_of(&target.state)] = match &target.rate {
                TermCoefficient::Constant { value } => CompiledHmmLogit::Constant(*value),
                TermCoefficient::Residual { id } => CompiledHmmLogit::Residual(
                    ids.iter().position(|i| i == id).expect("collected id"),
                ),
            };
        }
        rate_table[index_of(&row.from)] = compiled_row;
    }
    Ok(ChainTables {
        initial: order_row(initial)?,
        logit_states: reads,
        transition: table,
        transition_gap: gap_table,
        transition_rates: rate_table,
    })
}

/// Compiles the states' emissions and the logit tables of a single-endpoint chain.
pub fn build(
    states: &[HiddenState],
    initial: &[HiddenTarget],
    transitions: &[HiddenTransitionRow],
    transition_rates: &[HiddenGeneratorRow],
    parameters: &BTreeMap<SemanticId, f64>,
) -> Result<BuiltHiddenMarkov> {
    check_structure(states, initial, transitions, transition_rates)?;
    let ids = residual_ids(states, initial, transitions, transition_rates);
    let (compiled_states, uses_prediction) = build_states(states, parameters)?;
    let state_ids: Vec<SemanticId> = states.iter().map(|s| s.id.clone()).collect();
    let tables = build_tables(&state_ids, initial, transitions, transition_rates, &ids)?;
    Ok(BuiltHiddenMarkov {
        compiled: tables.with_states(compiled_states),
        residual_ids: ids,
        uses_prediction,
    })
}

/// The location and scale of a member's `normal` emission in one state, for a correlation
/// (issue #386); refused by name for any other emission.
pub fn correlated_location_scale(
    chain: &SemanticId,
    endpoint: &SemanticId,
    state: &HiddenState,
) -> Result<(Expression, Expression)> {
    let found = match &state.emission {
        HiddenEmission::Distribution { family, parameters } => {
            super::normal_location_scale(*family, parameters)?
        }
        HiddenEmission::MixedLikelihood { .. } => None,
    };
    found.ok_or_else(|| {
        chain_error(
            chain,
            format!(
                "a correlation needs a `normal` distribution emission, and member endpoint {} emits \
something else in state {}",
                endpoint.0, state.id.0
            ),
        )
    })
}
