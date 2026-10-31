//! Observed-lag Markov likelihoods (issue #82, stage 6).
//!
//! An `observed_lag_likelihood` endpoint likelihood conditions each record on the previous observed
//! value of its subject and endpoint (see `mantra-engine`'s `observed_lag` for the strict rule that
//! defines it). The previous value selects a library distribution: an `initial` branch when the
//! record has no lag, one branch per listed previous value (`transitions`, matched exactly, which
//! suits binary, ordinal and count states), and an optional `otherwise` branch for any other lag
//! (which suits a continuous or open-ended lag). A branch's parameters may carry `lagged` bindings,
//! so a parameter can also depend on the lag value or the time gap smoothly.
//!
//! The lag is *data*, so the likelihood is `select(has_lag, initial nll, select(lag = v_1, nll_1, ...))`
//! and every derivative with respect to the prediction, residual parameters and random effects is
//! the derivative of the taken branch. A record whose lag no transition names, and that has no
//! `otherwise`, is a record error rather than a silent fallback.

use super::{
    build as build_distribution, c, compiled_bindings_at, has_lagged_binding,
    residual_ids as distribution_residual_ids, BuiltDistribution, DistributionFamily,
    ParameterBinding, E,
};
use crate::{
    CompiledLagBranch, CompiledObservedLag, ExpectedInformationSupport, Expression,
    MixedExpectation, SelectComparison,
};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A library distribution a lag state selects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LagBranch {
    /// A library distribution; its parameters bind exactly as for a `distribution` endpoint, and a
    /// transition (not the initial) branch may also use `lagged` bindings.
    Distribution {
        family: DistributionFamily,
        parameters: BTreeMap<String, ParameterBinding>,
    },
}

impl LagBranch {
    fn family(&self) -> DistributionFamily {
        let Self::Distribution { family, .. } = self;
        *family
    }

    fn parameters(&self) -> &BTreeMap<String, ParameterBinding> {
        let Self::Distribution { parameters, .. } = self;
        parameters
    }
}

/// The branch used when the previous observed value equals `from`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LagTransition {
    pub from: f64,
    pub to: LagBranch,
}

fn structure_error(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("observed_lag_likelihood: {}", message.into()))
}

fn branches<'a>(
    initial: &'a LagBranch,
    transitions: &'a [LagTransition],
    otherwise: Option<&'a LagBranch>,
) -> Vec<&'a LagBranch> {
    let mut all = vec![initial];
    all.extend(transitions.iter().map(|transition| &transition.to));
    all.extend(otherwise);
    all
}

/// The residual parameter ids, in the order residual coordinates are laid out: each branch's ids
/// (canonical family order, lagged coefficients in term order) for the initial branch, then each
/// transition, then `otherwise`, keeping the first appearance of an id another branch also binds.
/// A record scores exactly one branch, so a parameter shared between branches (a common `sigma`)
/// is one coordinate, not a double count; the same id twice *within* a branch is rejected.
pub fn residual_ids(
    initial: &LagBranch,
    transitions: &[LagTransition],
    otherwise: Option<&LagBranch>,
) -> Vec<SemanticId> {
    let mut ids: Vec<SemanticId> = Vec::new();
    for branch in branches(initial, transitions, otherwise) {
        for id in distribution_residual_ids(branch.family(), branch.parameters()) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

/// Checks each branch's residual bindings exist and have compatible roles and domains.
pub fn validate_residual_bindings(
    initial: &LagBranch,
    transitions: &[LagTransition],
    otherwise: Option<&LagBranch>,
    parameters: &[crate::PopulationParameter],
) -> Result<()> {
    for branch in branches(initial, transitions, otherwise) {
        super::validate_residual_bindings(branch.family(), branch.parameters(), parameters)?;
    }
    Ok(())
}

/// An observed-lag likelihood compiled to likelihood slots, plus what a sampler needs.
pub struct BuiltObservedLag {
    pub built: BuiltDistribution,
    pub compiled: CompiledObservedLag,
    expected_information: ExpectedInformationSupport,
}

impl BuiltObservedLag {
    pub fn expected_information(&self) -> ExpectedInformationSupport {
        self.expected_information
    }
}

fn select(cmp: SelectComparison, lhs: E, rhs: E, then: E, otherwise: E) -> E {
    E(Expression::Select {
        cmp,
        smoothing: None,
        lhs: Box::new(lhs.0),
        rhs: Box::new(rhs.0),
        then: Box::new(then.0),
        otherwise: Box::new(otherwise.0),
    })
}

/// `select(has_lag = 0, initial, select(lag = from_1, branch_1, ..., otherwise))`. Where no branch
/// applies the chain ends in `ln(-1)`, which the evaluator reports as a domain error.
fn chain(initial: E, transitions: Vec<(f64, E)>, otherwise: Option<E>) -> E {
    let mut rest = otherwise.unwrap_or_else(|| c(-1.0).ln());
    for (from, expression) in transitions.into_iter().rev() {
        rest = select(
            SelectComparison::Eq,
            E(Expression::Lag),
            c(from),
            expression,
            rest,
        );
    }
    select(
        SelectComparison::Eq,
        E(Expression::HasLag),
        c(0.0),
        initial,
        rest,
    )
}

fn check_structure(
    initial: &LagBranch,
    transitions: &[LagTransition],
    otherwise: Option<&LagBranch>,
) -> Result<()> {
    if transitions.is_empty() && otherwise.is_none() {
        return Err(structure_error(
            "needs at least one transition or an `otherwise` branch; with only an initial branch \
it is a plain `distribution`",
        ));
    }
    if has_lagged_binding(initial.parameters()) {
        return Err(structure_error(
            "the initial branch scores a record with no lag, so it cannot use a `lagged` binding",
        ));
    }
    let mut seen_from: Vec<f64> = Vec::new();
    for transition in transitions {
        if !transition.from.is_finite() {
            return Err(structure_error(
                "a transition's `from` value must be finite",
            ));
        }
        if seen_from.contains(&transition.from) {
            return Err(structure_error(format!(
                "two transitions start from {}; merge them into one",
                transition.from
            )));
        }
        seen_from.push(transition.from);
    }
    let all = branches(initial, transitions, otherwise);
    let discrete: BTreeSet<bool> = all.iter().map(|b| b.family().is_discrete()).collect();
    if discrete.len() > 1 {
        return Err(structure_error(
            "cannot mix discrete and continuous distributions across branches: an endpoint's \
observations are one kind",
        ));
    }
    Ok(())
}

/// How the exact expected score-squared of a branch set can be evaluated, or why it cannot.
fn expectation_of(branches: &[&LagBranch]) -> std::result::Result<MixedExpectation, &'static str> {
    use DistributionFamily as F;
    if branches.iter().all(|b| b.family().is_discrete()) {
        let mut start = 0_i64;
        for branch in branches {
            if branch.family() == F::DiscreteUniform {
                if let Some(ParameterBinding::Constant { value }) = branch.parameters().get("lower")
                {
                    start = start.min(*value as i64);
                }
            }
        }
        return Ok(MixedExpectation::Enumerate { start });
    }
    let unit = |f: F| matches!(f, F::Beta | F::BetaProportion);
    let positive = |f: F| {
        matches!(
            f,
            F::Lognormal
                | F::Gamma
                | F::GammaMean
                | F::InvGamma
                | F::ChiSquare
                | F::Exponential
                | F::Weibull
                | F::WeibullPh
                | F::Gompertz
                | F::LogLogistic
                | F::Frechet
                | F::Rayleigh
        )
    };
    if branches.iter().all(|b| unit(b.family())) {
        Ok(MixedExpectation::Unit)
    } else if branches.iter().all(|b| positive(b.family())) {
        Ok(MixedExpectation::PositiveLine)
    } else {
        Err(
            "expected information of a continuous lagged likelihood without a closed form is \
evaluated only when every branch lives on (0, 1) or on the positive half line",
        )
    }
}

pub fn build(
    initial: &LagBranch,
    transitions: &[LagTransition],
    otherwise: Option<&LagBranch>,
) -> Result<BuiltObservedLag> {
    check_structure(initial, transitions, otherwise)?;
    let all = branches(initial, transitions, otherwise);
    let ids = residual_ids(initial, transitions, otherwise);
    for branch in &all {
        let mut seen = BTreeSet::new();
        for id in distribution_residual_ids(branch.family(), branch.parameters()) {
            if !seen.insert(id.clone()) {
                return Err(structure_error(format!(
                    "residual parameter {} is bound more than once within one {} branch; each \
residual coordinate belongs to one parameter or lag term of a branch",
                    id.0,
                    branch.family().name()
                )));
            }
        }
    }

    let mut built_branches = Vec::with_capacity(all.len());
    let mut compiled_branches = Vec::with_capacity(all.len());
    let mut uses_prediction = false;
    for branch in &all {
        let built = build_distribution(branch.family(), branch.parameters())?;
        // A branch whose parameters bind neither the prediction nor a lag term is legal (a state
        // with a fixed distribution); `uses_prediction` is required of the likelihood as a whole.
        uses_prediction |= built.uses_prediction;
        compiled_branches.push(CompiledLagBranch {
            family: branch.family(),
            bindings: compiled_bindings_at(branch.family(), branch.parameters(), &ids, 0),
        });
        built_branches.push(built);
    }

    let mut iter = built_branches.iter();
    let initial_built = iter.next().expect("an initial branch");
    let transition_built: Vec<&BuiltDistribution> = iter.by_ref().take(transitions.len()).collect();
    let otherwise_built = iter.next();

    let observed_nll = chain(
        E(initial_built.observed_nll.clone()),
        transitions
            .iter()
            .zip(&transition_built)
            .map(|(transition, built)| (transition.from, E(built.observed_nll.clone())))
            .collect(),
        otherwise_built.map(|built| E(built.observed_nll.clone())),
    );

    // A censoring direction is available for the whole likelihood only when every branch's own
    // `distribution::build` supplied it (issue #82, stage 8e): the record's lag picks exactly one
    // branch at runtime, so the compiled expression must be defined whichever branch is taken.
    // Mirrors `expected_observation`'s same all-or-nothing chaining below.
    let chain_direction = |select: fn(&BuiltDistribution) -> Option<&Expression>| {
        let selected = std::iter::once(initial_built)
            .chain(transition_built.iter().copied())
            .chain(otherwise_built)
            .map(|built| select(built).cloned())
            .collect::<Option<Vec<_>>>();
        selected.map(|branches| {
            let mut branches = branches.into_iter();
            let initial = E(branches.next().unwrap());
            let transitions_e: Vec<(f64, E)> = transitions
                .iter()
                .map(|t| t.from)
                .zip(branches.by_ref().take(transitions.len()))
                .map(|(from, expr)| (from, E(expr)))
                .collect();
            let otherwise_e = branches.next().map(E);
            chain(initial, transitions_e, otherwise_e).0
        })
    };
    let censored_nll = chain_direction(|built| built.censored_nll.as_ref());
    let right_censored_nll = chain_direction(|built| built.right_censored_nll.as_ref());
    let interval_censored_nll = chain_direction(|built| built.interval_censored_nll.as_ref());

    let expected_observation = {
        let selected = std::iter::once(initial_built)
            .chain(transition_built.iter().copied())
            .chain(otherwise_built)
            .map(|built| built.expected_observation.clone())
            .collect::<Option<Vec<_>>>();
        selected.map(|means| {
            let mut means = means.into_iter();
            let initial_mean = E(means.next().unwrap());
            let transition_means: Vec<(f64, E)> = transitions
                .iter()
                .map(|t| t.from)
                .zip(means.by_ref().take(transitions.len()))
                .map(|(from, mean)| (from, E(mean)))
                .collect();
            let otherwise_mean = means.next().map(E);
            chain(initial_mean, transition_means, otherwise_mean).0
        })
    };

    // Closed form wherever every branch has one; otherwise the exact expectation evaluated at run
    // time (counts summed, continuous parts integrated), otherwise unsupported.
    let closed_form: Vec<Option<&Expression>> = std::iter::once(initial_built)
        .chain(transition_built.iter().copied())
        .chain(otherwise_built)
        .map(|built| built.fisher_weight.as_ref().ok())
        .collect();
    let first_reason = std::iter::once(initial_built)
        .chain(transition_built.iter().copied())
        .chain(otherwise_built)
        .find_map(|built| built.fisher_weight.as_ref().err().copied());
    let (fisher_weight, expected_information, expectation) =
        if closed_form.iter().all(Option::is_some) {
            let mut weights = closed_form.into_iter().map(|w| E(w.unwrap().clone()));
            let initial_weight = weights.next().unwrap();
            let transition_weights: Vec<(f64, E)> = transitions
                .iter()
                .map(|t| t.from)
                .zip(weights.by_ref().take(transitions.len()))
                .collect();
            let otherwise_weight = weights.next();
            (
                Ok(chain(initial_weight, transition_weights, otherwise_weight).0),
                ExpectedInformationSupport::ClosedForm,
                None,
            )
        } else {
            match expectation_of(&all) {
                Ok(expectation) => (
                    Err(first_reason.unwrap_or("no closed-form Fisher weight")),
                    ExpectedInformationSupport::Enumerated,
                    Some(expectation),
                ),
                Err(reason) => (
                    Err(reason),
                    ExpectedInformationSupport::Unsupported(reason),
                    None,
                ),
            }
        };

    let mut compiled_iter = compiled_branches.into_iter();
    let compiled_initial = compiled_iter.next().expect("an initial branch");
    let compiled_transitions: Vec<(f64, CompiledLagBranch)> = transitions
        .iter()
        .map(|t| t.from)
        .zip(compiled_iter.by_ref().take(transitions.len()))
        .collect();
    let compiled_otherwise = compiled_iter.next();

    Ok(BuiltObservedLag {
        built: BuiltDistribution {
            observed_nll: observed_nll.0,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            expected_observation,
            fisher_weight,
            residual_ids: ids,
            uses_prediction,
            uses_lag: true,
        },
        compiled: CompiledObservedLag {
            initial: compiled_initial,
            transitions: compiled_transitions,
            otherwise: compiled_otherwise,
            expectation,
        },
        expected_information,
    })
}
