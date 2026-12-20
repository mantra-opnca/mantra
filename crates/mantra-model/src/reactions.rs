//! Reaction declarations on a `generic_ode` component (issue #329, slice 3; `docs/qsp.md`, "The
//! reaction-declaration decision"; `docs/model-ir.md`, "Reactions").
//!
//! A reaction names its signed stoichiometry over the component's states and a rate, in amount
//! per time. The component's `derivatives` stay the dynamics every evaluator reads; a declaration
//! is a claim about them that the compiler **proves**: each state's derivative must equal
//! `sum_j N_sj v_j` exactly, by a structural normal form (sums of signed, scaled products, products
//! distributed over sums, every other node a canonical factor), never by evaluating either side at
//! sample points. A mismatch is refused, naming the terms that do not match. Authoring writes the
//! derivatives from the reactions (`mantra model derive-derivatives`), and an importer writes both.
//!
//! What a verified declaration gives the plan: the stoichiometry matrix `N`, the rate expressions
//! (for reaction-resolved flux traces and the model map's declared flows) and the conserved
//! moieties, a basis of the left null space of `N` found by exact rational elimination, so a
//! conservation audit and an equilibration's dependent rows read the stoichiometry and are never
//! inferred from the dynamics. Physical fluxes are never inferred from opposite signs in
//! arbitrary derivative expressions.

use crate::{expression_leaf_ids, Expression, SemanticId};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One declared reaction of a `generic_ode` component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reaction {
    pub id: SemanticId,
    /// Signed stoichiometric coefficients by state: negative for a species the reaction consumes,
    /// positive for one it produces. A zero coefficient is refused (a modifier is read by the
    /// rate, not listed here).
    pub stoichiometry: BTreeMap<SemanticId, f64>,
    pub rate: ReactionRate,
    /// What the rate is written in. `amount` (the default, omitted from the canonical form): the
    /// rate is in state amount per time. `concentration`: the rate is in concentration per time
    /// in one declared volume, and the flux is `volume * rate`.
    #[serde(default, skip_serializing_if = "ReactionBasis::is_amount")]
    pub basis: ReactionBasis,
}

/// A reaction's rate law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReactionRate {
    /// Mass action: `forward * prod_r x_r^|n_r|` over the consumed species, minus `reverse *
    /// prod_p x_p^n_p` over the produced species where a reverse constant is declared. A
    /// reversible reaction is written so, or as two reactions; it is never inferred.
    MassAction {
        forward: Expression,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reverse: Option<Expression>,
    },
    /// An ordinary expression over states, parameters, covariates and time.
    Expression { expression: Expression },
}

/// The unit basis of a reaction's rate.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReactionBasis {
    #[default]
    Amount,
    /// The rate is in concentration per time in `volume`, and a mass-action term reads each
    /// species as `x / volume`. The volume may read constants, parameters, individual parameters
    /// and covariates; one that reads a state or time is a time-varying volume and is refused.
    Concentration { volume: Expression },
}

impl ReactionBasis {
    pub fn is_amount(&self) -> bool {
        matches!(self, Self::Amount)
    }
}

/// A conserved moiety: `sum_i coefficients[i] x_i` is constant along every solution, because the
/// coefficient vector is in the left null space of the stoichiometry matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConservedMoiety {
    /// `(state, coefficient)`, the coefficients scaled to integers where the stoichiometry is
    /// integer, the first nonzero positive.
    pub coefficients: Vec<(SemanticId, f64)>,
}

/// A verified reaction declaration, as the plan carries it.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledReactions {
    pub ids: Vec<SemanticId>,
    /// `stoichiometry[i][j]`: state `i`, reaction `j`.
    pub stoichiometry: Vec<Vec<f64>>,
    /// Each reaction's flux in state amount per time (basis applied).
    pub fluxes: Vec<Expression>,
    /// The conserved moieties, `None` where they are not determined exactly (a coefficient
    /// with more than six decimal places, or an elimination past `i128`).
    pub conserved: Option<Vec<ConservedMoiety>>,
    /// The states, parameters and covariates each flux reads (for the model map's declared flows).
    pub reads: Vec<BTreeSet<SemanticId>>,
}

impl CompiledReactions {
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.ids.iter().position(|r| r.0 == id)
    }

    /// What `inspect-model` reports: the reactions, the stoichiometry by state (zero entries
    /// left out), how the declaration was verified and the conserved moieties.
    pub fn summary(&self, states: &[SemanticId]) -> serde_json::Value {
        let stoichiometry: BTreeMap<&str, BTreeMap<&str, f64>> = states
            .iter()
            .zip(&self.stoichiometry)
            .map(|(state, row)| {
                (
                    state.0.as_str(),
                    self.ids
                        .iter()
                        .zip(row)
                        .filter(|(_, n)| **n != 0.0)
                        .map(|(id, n)| (id.0.as_str(), *n))
                        .collect(),
                )
            })
            .collect();
        serde_json::json!({
            "reactions": self.ids.iter().map(|id| id.0.as_str()).collect::<Vec<_>>(),
            "stoichiometry": stoichiometry,
            "verified": "derivatives equal N v by structural normal form",
            "conserved_moieties": self.conserved.as_ref().map(|moieties| moieties.iter().map(|moiety| {
                moiety.coefficients.iter().map(|(s, c)| (s.0.clone(), *c)).collect::<BTreeMap<_, _>>()
            }).collect::<Vec<_>>()),
        })
    }
}

fn product(mut factors: Vec<Expression>) -> Expression {
    match factors.len() {
        0 => Expression::Constant { value: 1.0 },
        1 => factors.remove(0),
        _ => Expression::Multiply { args: factors },
    }
}

fn mass_action_side(
    stoichiometry: &BTreeMap<SemanticId, f64>,
    sign: f64,
    volume: Option<&Expression>,
) -> Vec<Expression> {
    let mut factors = Vec::new();
    for (state, &n) in stoichiometry {
        if n * sign <= 0.0 {
            continue;
        }
        let order = n.abs();
        let species = match volume {
            None => Expression::State { id: state.clone() },
            Some(v) => Expression::Divide {
                numerator: Box::new(Expression::State { id: state.clone() }),
                denominator: Box::new(v.clone()),
            },
        };
        if order.fract() == 0.0 && order <= 8.0 {
            for _ in 0..order as usize {
                factors.push(species.clone());
            }
        } else {
            factors.push(Expression::Pow {
                base: Box::new(species),
                exponent: Box::new(Expression::Constant { value: order }),
            });
        }
    }
    factors
}

/// The reaction's flux in state amount per time.
pub fn reaction_flux(reaction: &Reaction) -> Expression {
    let volume = match &reaction.basis {
        ReactionBasis::Amount => None,
        ReactionBasis::Concentration { volume } => Some(volume),
    };
    let rate = match &reaction.rate {
        ReactionRate::Expression { expression } => expression.clone(),
        ReactionRate::MassAction { forward, reverse } => {
            let mut forward_factors = vec![forward.clone()];
            forward_factors.extend(mass_action_side(&reaction.stoichiometry, -1.0, volume));
            let forward_term = product(forward_factors);
            match reverse {
                None => forward_term,
                Some(reverse) => {
                    let mut reverse_factors = vec![reverse.clone()];
                    reverse_factors.extend(mass_action_side(&reaction.stoichiometry, 1.0, volume));
                    Expression::Subtract {
                        left: Box::new(forward_term),
                        right: Box::new(product(reverse_factors)),
                    }
                }
            }
        }
    };
    match volume {
        None => rate,
        Some(volume) => Expression::Multiply {
            args: vec![volume.clone(), rate],
        },
    }
}

/// `sum_j N_sj v_j` for one state, as authoring writes it: a reaction with coefficient `1` adds
/// its flux, `-1` subtracts it, any other coefficient multiplies it.
pub fn derivative_from_reactions(state: &SemanticId, reactions: &[Reaction]) -> Expression {
    let mut terms: Vec<Expression> = Vec::new();
    for reaction in reactions {
        let Some(&n) = reaction.stoichiometry.get(state) else {
            continue;
        };
        let flux = reaction_flux(reaction);
        let term = if n == 1.0 {
            flux
        } else if n == -1.0 {
            Expression::Negate {
                arg: Box::new(flux),
            }
        } else {
            Expression::Multiply {
                args: vec![Expression::Constant { value: n }, flux],
            }
        };
        terms.push(term);
    }
    match terms.len() {
        0 => Expression::Constant { value: 0.0 },
        1 => terms.remove(0),
        _ => Expression::Add { args: terms },
    }
}

// ---------------------------------------------------------------------------------------------
// The structural normal form.

/// The largest number of monomials a normal form may hold before the proof gives up by name.
const MAXIMUM_TERMS: usize = 4096;

/// A monomial: canonical factors with integer exponents (no zero exponent).
type Monomial = BTreeMap<String, i32>;

/// `sum coefficient * monomial`.
#[derive(Debug, Clone, Default, PartialEq)]
struct Polynomial(BTreeMap<Vec<(String, i32)>, f64>);

impl Polynomial {
    fn constant(value: f64) -> Self {
        let mut terms = BTreeMap::new();
        if value != 0.0 {
            terms.insert(Vec::new(), value);
        }
        Self(terms)
    }

    fn atom(key: String, exponent: i32) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(vec![(key, exponent)], 1.0);
        Self(terms)
    }

    fn add(mut self, other: &Self, sign: f64) -> Self {
        for (monomial, coefficient) in &other.0 {
            *self.0.entry(monomial.clone()).or_insert(0.0) += sign * coefficient;
        }
        self
    }

    fn multiply(&self, other: &Self) -> Result<Self> {
        let mut out: BTreeMap<Vec<(String, i32)>, f64> = BTreeMap::new();
        for (a, ca) in &self.0 {
            for (b, cb) in &other.0 {
                let mut merged: Monomial = a.iter().cloned().collect();
                for (key, exponent) in b {
                    let entry = merged.entry(key.clone()).or_insert(0);
                    *entry += exponent;
                    if *entry == 0 {
                        merged.remove(key);
                    }
                }
                *out.entry(merged.into_iter().collect()).or_insert(0.0) += ca * cb;
                if out.len() > MAXIMUM_TERMS {
                    return Err(MantraError::Validation("too_large".into()));
                }
            }
        }
        Ok(Self(out))
    }

    fn single_atom(&self) -> Option<(String, i32)> {
        if self.0.len() != 1 {
            return None;
        }
        let (monomial, coefficient) = self.0.iter().next()?;
        (*coefficient == 1.0 && monomial.len() == 1).then(|| monomial[0].clone())
    }

    /// The terms whose coefficients differ by more than the comparison's tolerance, each with
    /// the difference `self - other`.
    fn difference(&self, other: &Self) -> Vec<(Vec<(String, i32)>, f64)> {
        let scale = self
            .0
            .values()
            .chain(other.0.values())
            .fold(0.0f64, |m, c| m.max(c.abs()))
            .max(1.0);
        let keys: BTreeSet<_> = self.0.keys().chain(other.0.keys()).cloned().collect();
        keys.into_iter()
            .filter_map(|key| {
                let d = self.0.get(&key).copied().unwrap_or(0.0)
                    - other.0.get(&key).copied().unwrap_or(0.0);
                (d.abs() > 1e-12 * scale).then_some((key, d))
            })
            .collect()
    }
}

fn canonical_key(expression: &Expression) -> String {
    String::from_utf8(
        serde_json_canonicalizer::to_vec(expression).expect("an expression serializes"),
    )
    .expect("canonical JSON is UTF-8")
}

/// The structural normal form of `expression`: add, subtract, negate and multiply flattened and
/// distributed; division by a constant scaled; a division by anything else and an integer power of
/// a single factor carried as negative or integer exponents; every other node one factor, keyed by
/// its canonical JSON.
fn normal_form(expression: &Expression) -> Result<Polynomial> {
    Ok(match expression {
        Expression::Constant { value } => Polynomial::constant(*value),
        Expression::Add { args } => {
            let mut total = Polynomial::default();
            for arg in args {
                total = total.add(&normal_form(arg)?, 1.0);
            }
            total
        }
        Expression::Subtract { left, right } => normal_form(left)?.add(&normal_form(right)?, -1.0),
        Expression::Negate { arg } => Polynomial::default().add(&normal_form(arg)?, -1.0),
        Expression::Multiply { args } => {
            let mut total = Polynomial::constant(1.0);
            for arg in args {
                total = total.multiply(&normal_form(arg)?)?;
            }
            total
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            let numerator = normal_form(numerator)?;
            let denominator_form = normal_form(denominator)?;
            if denominator_form.0.len() == 1 {
                let (monomial, coefficient) = denominator_form.0.iter().next().unwrap();
                if *coefficient != 0.0 {
                    let inverse = Polynomial(BTreeMap::from([(
                        monomial.iter().map(|(k, e)| (k.clone(), -e)).collect(),
                        1.0 / coefficient,
                    )]));
                    return numerator.multiply(&inverse);
                }
            }
            numerator.multiply(&Polynomial::atom(canonical_key(denominator), -1))?
        }
        Expression::Pow { base, exponent } => {
            if let Expression::Constant { value } = exponent.as_ref() {
                if value.fract() == 0.0 && value.abs() <= 8.0 {
                    let base_form = normal_form(base)?;
                    let k = *value as i32;
                    if let Some((key, e)) = base_form.single_atom() {
                        return Ok(Polynomial::atom(key, e * k));
                    }
                    if k >= 0 {
                        let mut total = Polynomial::constant(1.0);
                        for _ in 0..k {
                            total = total.multiply(&base_form)?;
                        }
                        return Ok(total);
                    }
                }
            }
            Polynomial::atom(canonical_key(expression), 1)
        }
        other => Polynomial::atom(canonical_key(other), 1),
    })
}

fn describe(monomial: &[(String, i32)], coefficient: f64) -> String {
    if monomial.is_empty() {
        return format!("{coefficient}");
    }
    let factors: Vec<String> = monomial
        .iter()
        .map(|(key, e)| {
            let short = short_factor(key);
            if *e == 1 {
                short
            } else {
                format!("{short}^{e}")
            }
        })
        .collect();
    format!("{coefficient} * {}", factors.join(" * "))
}

/// A factor's canonical JSON shortened to `op(id)` where it is a leaf.
fn short_factor(key: &str) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(key) {
        if let (Some(op), Some(id)) = (value["op"].as_str(), value["id"].as_str()) {
            return format!("{op}({id})");
        }
    }
    key.to_string()
}

/// Verifies a component's reaction declaration against its derivatives and compiles it.
pub(crate) fn compile_reactions(
    component: &SemanticId,
    compartments: &[SemanticId],
    derivatives: &[Expression],
    reactions: &[Reaction],
) -> Result<Option<CompiledReactions>> {
    if reactions.is_empty() {
        return Ok(None);
    }
    let what =
        |reaction: &Reaction| format!("generic_ode {} reaction {}", component.0, reaction.id.0);
    let mut ids = BTreeSet::new();
    for reaction in reactions {
        if !ids.insert(reaction.id.0.clone()) {
            return Err(MantraError::Validation(format!(
                "generic_ode {}: duplicate reaction {}",
                component.0, reaction.id.0
            )));
        }
        if reaction.stoichiometry.is_empty() {
            return Err(MantraError::Validation(format!(
                "{}: declares no stoichiometry",
                what(reaction)
            )));
        }
        for (state, &n) in &reaction.stoichiometry {
            if !compartments.contains(state) {
                return Err(MantraError::Validation(format!(
                    "{}: stoichiometry names {}, which is not a state of the component",
                    what(reaction),
                    state.0
                )));
            }
            if !n.is_finite() || n == 0.0 {
                return Err(MantraError::Validation(format!(
                    "{}: the stoichiometric coefficient of {} is {n}; a coefficient is a finite, \
                     nonzero number (a modifier is read by the rate, not listed)",
                    what(reaction),
                    state.0
                )));
            }
        }
        if let ReactionBasis::Concentration { volume } = &reaction.basis {
            if expression_reads_state_or_time(volume) {
                return Err(MantraError::Unsupported(format!(
                    "{}: its volume reads a state or the event time; a time-varying volume is \
                     not supported (issue #329)",
                    what(reaction)
                )));
            }
        }
        if let ReactionRate::MassAction { reverse, .. } = &reaction.rate {
            let consumes = reaction.stoichiometry.values().any(|n| *n < 0.0);
            let produces = reaction.stoichiometry.values().any(|n| *n > 0.0);
            if reverse.is_some() && !(consumes && produces) {
                return Err(MantraError::Validation(format!(
                    "{}: a reverse mass-action constant needs both consumed and produced species",
                    what(reaction)
                )));
            }
        }
    }
    // The proof, state by state.
    for (index, state) in compartments.iter().enumerate() {
        let declared = derivative_from_reactions(state, reactions);
        let too_large = |e: MantraError| match e {
            MantraError::Validation(m) if m == "too_large" => MantraError::Unsupported(format!(
                "generic_ode {}: the derivative of {} is too large for the structural proof \
                 against its reactions (more than {MAXIMUM_TERMS} terms after expansion)",
                component.0, state.0
            )),
            other => other,
        };
        let authored = normal_form(&derivatives[index]).map_err(too_large)?;
        let expected = normal_form(&declared).map_err(too_large)?;
        let difference = authored.difference(&expected);
        if !difference.is_empty() {
            let shown: Vec<String> = difference
                .iter()
                .take(6)
                .map(|(m, d)| describe(m, *d))
                .collect();
            return Err(MantraError::Validation(format!(
                "generic_ode {}: the derivative of {} is not the sum of its declared reactions' \
                 fluxes times their stoichiometry; derivative minus N v has the terms [{}]{}. \
                 Write the derivatives from the reactions (`mantra model derive-derivatives`) or \
                 correct the declaration",
                component.0,
                state.0,
                shown.join(", "),
                if difference.len() > 6 {
                    format!(" and {} more", difference.len() - 6)
                } else {
                    String::new()
                }
            )));
        }
    }
    let stoichiometry: Vec<Vec<f64>> = compartments
        .iter()
        .map(|state| {
            reactions
                .iter()
                .map(|r| r.stoichiometry.get(state).copied().unwrap_or(0.0))
                .collect()
        })
        .collect();
    let fluxes: Vec<Expression> = reactions.iter().map(reaction_flux).collect();
    let reads = fluxes
        .iter()
        .map(|flux| {
            ["state", "fixed", "individual", "covariate"]
                .iter()
                .flat_map(|op| expression_leaf_ids(flux, op))
                .collect()
        })
        .collect();
    let conserved = conserved_moieties(compartments, &stoichiometry);
    Ok(Some(CompiledReactions {
        ids: reactions.iter().map(|r| r.id.clone()).collect(),
        stoichiometry,
        fluxes,
        conserved,
        reads,
    }))
}

/// Whether a component's derivatives are proved equal to `N v` of `reactions`: the compiler's own
/// check, for an authoring operation that rewrites the derivatives from the reactions.
pub fn verify_reactions(
    component: &SemanticId,
    compartments: &[SemanticId],
    derivatives: &[Expression],
    reactions: &[Reaction],
) -> Result<()> {
    compile_reactions(component, compartments, derivatives, reactions).map(|_| ())
}

fn expression_reads_state_or_time(expression: &Expression) -> bool {
    let value = serde_json::to_value(expression).expect("an expression serializes");
    fn walk(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                matches!(
                    map.get("op").and_then(|op| op.as_str()),
                    Some("state" | "time" | "time_since" | "time_until" | "nominal_time")
                ) || map.values().any(walk)
            }
            serde_json::Value::Array(items) => items.iter().any(walk),
            _ => false,
        }
    }
    walk(&value)
}

// ---------------------------------------------------------------------------------------------
// Conserved moieties by exact rational elimination.

#[derive(Debug, Clone, Copy, PartialEq)]
struct Rational {
    numerator: i128,
    denominator: i128,
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Rational {
    fn new(numerator: i128, denominator: i128) -> Self {
        let g = gcd(numerator, denominator).max(1);
        let sign = if denominator < 0 { -1 } else { 1 };
        Self {
            numerator: sign * numerator / g,
            denominator: sign * denominator / g,
        }
    }
    fn zero() -> Self {
        Self::new(0, 1)
    }
    fn is_zero(self) -> bool {
        self.numerator == 0
    }
    /// An exact rational for a coefficient with at most six decimal places, or `None`.
    fn of(value: f64) -> Option<Self> {
        let scaled = value * 1e6;
        (scaled.fract().abs() < 1e-9 && scaled.abs() < 1e15)
            .then(|| Self::new(scaled.round() as i128, 1_000_000))
    }
    fn sub(self, other: Self) -> Option<Self> {
        Some(Self::new(
            self.numerator
                .checked_mul(other.denominator)?
                .checked_sub(other.numerator.checked_mul(self.denominator)?)?,
            self.denominator.checked_mul(other.denominator)?,
        ))
    }
    fn mul(self, other: Self) -> Option<Self> {
        Some(Self::new(
            self.numerator.checked_mul(other.numerator)?,
            self.denominator.checked_mul(other.denominator)?,
        ))
    }
    fn div(self, other: Self) -> Option<Self> {
        Some(Self::new(
            self.numerator.checked_mul(other.denominator)?,
            self.denominator.checked_mul(other.numerator)?,
        ))
    }
}

/// A basis of `{c : c' N = 0}`, by Gauss-Jordan elimination of `N'` over the rationals: each free
/// column of the reduced `N'` gives one vector. `None` where it is not determined exactly: a
/// coefficient with more than six decimal places, or an elimination past `i128`.
#[allow(clippy::needless_range_loop)]
fn conserved_moieties(
    states: &[SemanticId],
    stoichiometry: &[Vec<f64>],
) -> Option<Vec<ConservedMoiety>> {
    let n = states.len();
    let m = stoichiometry.first().map_or(0, Vec::len);
    // Rows: reactions; columns: states (the matrix N').
    let mut rows: Vec<Vec<Rational>> = Vec::with_capacity(m);
    for j in 0..m {
        rows.push(
            (0..n)
                .map(|i| Rational::of(stoichiometry[i][j]))
                .collect::<Option<Vec<_>>>()?,
        );
    }
    let mut pivots: Vec<usize> = Vec::new();
    let mut rank = 0;
    for column in 0..n {
        if rank == rows.len() {
            break;
        }
        let Some(pivot) = (rank..rows.len()).find(|&r| !rows[r][column].is_zero()) else {
            continue;
        };
        rows.swap(rank, pivot);
        let lead = rows[rank][column];
        for c in 0..n {
            rows[rank][c] = rows[rank][c].div(lead)?;
        }
        for r in 0..rows.len() {
            if r != rank && !rows[r][column].is_zero() {
                let factor = rows[r][column];
                for c in 0..n {
                    rows[r][c] = rows[r][c].sub(factor.mul(rows[rank][c])?)?;
                }
            }
        }
        pivots.push(column);
        rank += 1;
    }
    let mut out = Vec::new();
    for free in (0..n).filter(|c| !pivots.contains(c)) {
        let mut vector = vec![Rational::zero(); n];
        vector[free] = Rational::new(1, 1);
        for (r, &pivot) in pivots.iter().enumerate() {
            vector[pivot] = Rational::zero().sub(rows[r][free])?;
        }
        // Scale to integers, first nonzero positive.
        let mut lcm = 1i128;
        for r in &vector {
            lcm = (lcm / gcd(lcm, r.denominator)).checked_mul(r.denominator)?;
        }
        let mut integers = vector
            .iter()
            .map(|r| r.numerator.checked_mul(lcm / r.denominator))
            .collect::<Option<Vec<i128>>>()?;
        let g = integers.iter().fold(0i128, |g, v| gcd(g, *v)).max(1);
        integers.iter_mut().for_each(|v| *v /= g);
        if integers.iter().find(|v| **v != 0).is_some_and(|v| *v < 0) {
            integers.iter_mut().for_each(|v| *v = -*v);
        }
        out.push(ConservedMoiety {
            coefficients: states
                .iter()
                .zip(&integers)
                .filter(|(_, c)| **c != 0)
                .map(|(s, c)| (s.clone(), *c as f64))
                .collect(),
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(id: &str) -> Expression {
        Expression::State {
            id: SemanticId(id.into()),
        }
    }
    fn fixed(id: &str) -> Expression {
        Expression::Fixed {
            id: SemanticId(id.into()),
        }
    }

    fn binding() -> Vec<Reaction> {
        vec![Reaction {
            id: SemanticId("bind".into()),
            stoichiometry: BTreeMap::from([
                (SemanticId("L".into()), -1.0),
                (SemanticId("R".into()), -1.0),
                (SemanticId("C".into()), 1.0),
            ]),
            rate: ReactionRate::MassAction {
                forward: fixed("KON"),
                reverse: Some(fixed("KOFF")),
            },
            basis: ReactionBasis::Amount,
        }]
    }

    #[test]
    fn an_authored_derivative_in_another_arrangement_is_proved_equal() {
        let states: Vec<SemanticId> = ["L", "R", "C"]
            .iter()
            .map(|s| SemanticId(s.to_string()))
            .collect();
        // dL/dt = KOFF*C - L*KON*R, written in a different order and grouping.
        let dl = Expression::Subtract {
            left: Box::new(Expression::Multiply {
                args: vec![fixed("KOFF"), state("C")],
            }),
            right: Box::new(Expression::Multiply {
                args: vec![
                    state("L"),
                    Expression::Multiply {
                        args: vec![fixed("KON"), state("R")],
                    },
                ],
            }),
        };
        let dc = Expression::Negate {
            arg: Box::new(dl.clone()),
        };
        let compiled = compile_reactions(
            &SemanticId("pd".into()),
            &states,
            &[dl.clone(), dl, dc],
            &binding(),
        )
        .unwrap()
        .unwrap();
        // L + C and R + C are conserved.
        let conserved = compiled.conserved.as_ref().unwrap();
        assert_eq!(conserved.len(), 2);
        for moiety in conserved {
            let total: f64 = moiety
                .coefficients
                .iter()
                .map(|(s, c)| {
                    c * compiled.stoichiometry[states.iter().position(|x| x == s).unwrap()][0]
                })
                .sum();
            assert_eq!(total, 0.0);
        }
    }

    #[test]
    fn a_derivative_that_differs_from_n_v_is_refused_naming_the_terms() {
        let states: Vec<SemanticId> = ["L", "R", "C"]
            .iter()
            .map(|s| SemanticId(s.to_string()))
            .collect();
        let reactions = binding();
        let mut derivatives: Vec<Expression> = states
            .iter()
            .map(|s| derivative_from_reactions(s, &reactions))
            .collect();
        // A stray degradation of C, not declared as a reaction.
        derivatives[2] = Expression::Subtract {
            left: Box::new(derivatives[2].clone()),
            right: Box::new(Expression::Multiply {
                args: vec![fixed("KDEG"), state("C")],
            }),
        };
        let error = compile_reactions(&SemanticId("pd".into()), &states, &derivatives, &reactions)
            .unwrap_err()
            .to_string();
        assert!(error.contains("derivative of C"), "{error}");
        assert!(
            error.contains("fixed(KDEG)") && error.contains("state(C)"),
            "{error}"
        );
    }

    #[test]
    fn refusals_are_named() {
        let states: Vec<SemanticId> = ["A", "B"]
            .iter()
            .map(|s| SemanticId(s.to_string()))
            .collect();
        let derivatives = vec![Expression::Constant { value: 0.0 }; 2];
        let reaction = |stoichiometry: Vec<(&str, f64)>, basis| Reaction {
            id: SemanticId("r".into()),
            stoichiometry: stoichiometry
                .into_iter()
                .map(|(s, n)| (SemanticId(s.into()), n))
                .collect(),
            rate: ReactionRate::Expression {
                expression: fixed("K"),
            },
            basis,
        };
        for (r, needle) in [
            (
                reaction(vec![("X", 1.0)], ReactionBasis::Amount),
                "not a state",
            ),
            (reaction(vec![("A", 0.0)], ReactionBasis::Amount), "nonzero"),
            (
                reaction(
                    vec![("A", -1.0)],
                    ReactionBasis::Concentration { volume: state("B") },
                ),
                "time-varying volume",
            ),
        ] {
            let error = compile_reactions(&SemanticId("c".into()), &states, &derivatives, &[r])
                .unwrap_err()
                .to_string();
            assert!(error.contains(needle), "{error}");
        }
    }

    #[test]
    fn a_concentration_basis_mass_action_flux_scales_by_its_volume() {
        let r = Reaction {
            id: SemanticId("deg".into()),
            stoichiometry: BTreeMap::from([(SemanticId("A".into()), -2.0)]),
            rate: ReactionRate::MassAction {
                forward: fixed("K"),
                reverse: None,
            },
            basis: ReactionBasis::Concentration { volume: fixed("V") },
        };
        // V * K * (A / V)^2 == K * A^2 / V, by the normal form.
        let flux = normal_form(&reaction_flux(&r)).unwrap();
        let expected = normal_form(&Expression::Divide {
            numerator: Box::new(Expression::Multiply {
                args: vec![fixed("K"), state("A"), state("A")],
            }),
            denominator: Box::new(fixed("V")),
        })
        .unwrap();
        assert!(flux.difference(&expected).is_empty());
    }

    fn ids(names: &[&str]) -> Vec<SemanticId> {
        names.iter().map(|s| SemanticId(s.to_string())).collect()
    }

    fn constant(value: f64) -> Expression {
        Expression::Constant { value }
    }

    fn reaction(id: &str, stoichiometry: &[(&str, f64)], rate: ReactionRate) -> Reaction {
        Reaction {
            id: SemanticId(id.into()),
            stoichiometry: stoichiometry
                .iter()
                .map(|(s, n)| (SemanticId(s.to_string()), *n))
                .collect(),
            rate,
            basis: ReactionBasis::Amount,
        }
    }

    fn expression_rate(expression: Expression) -> ReactionRate {
        ReactionRate::Expression { expression }
    }

    #[test]
    fn the_summary_lists_the_stoichiometry_by_state_and_the_conserved_moieties() {
        let states = ids(&["L", "R", "C"]);
        let reactions = binding();
        let derivatives: Vec<Expression> = states
            .iter()
            .map(|s| derivative_from_reactions(s, &reactions))
            .collect();
        let compiled =
            compile_reactions(&SemanticId("pd".into()), &states, &derivatives, &reactions)
                .unwrap()
                .unwrap();
        assert_eq!(compiled.index_of("bind"), Some(0));
        assert_eq!(compiled.index_of("other"), None);
        // N' = [-1, -1, 1] reduces to [1, 1, -1]: the free columns R and C give L - R and L + C.
        assert_eq!(
            compiled.summary(&states),
            serde_json::json!({
                "reactions": ["bind"],
                "stoichiometry": {"L": {"bind": -1.0}, "R": {"bind": -1.0}, "C": {"bind": 1.0}},
                "verified": "derivatives equal N v by structural normal form",
                "conserved_moieties": [{"L": 1.0, "R": -1.0}, {"C": 1.0, "L": 1.0}],
            })
        );
        // A state no reaction changes has an empty row, and is conserved alone.
        let states = ids(&["L", "R", "C", "X"]);
        let mut derivatives = derivatives;
        derivatives.push(constant(0.0));
        let compiled =
            compile_reactions(&SemanticId("pd".into()), &states, &derivatives, &reactions)
                .unwrap()
                .unwrap();
        let summary = compiled.summary(&states);
        assert_eq!(summary["stoichiometry"]["X"], serde_json::json!({}));
        assert_eq!(
            summary["conserved_moieties"],
            serde_json::json!([{"L": 1.0, "R": -1.0}, {"C": 1.0, "L": 1.0}, {"X": 1.0}])
        );
    }

    #[test]
    fn a_coefficient_past_six_decimals_leaves_the_moieties_undetermined() {
        let states = ids(&["A", "B"]);
        let reactions = vec![reaction(
            "convert",
            &[("A", -1.0), ("B", 0.1234567)],
            expression_rate(fixed("K")),
        )];
        let derivatives: Vec<Expression> = states
            .iter()
            .map(|s| derivative_from_reactions(s, &reactions))
            .collect();
        // B's coefficient is neither 1 nor -1, so it multiplies the flux.
        assert_eq!(
            derivatives[1],
            Expression::Multiply {
                args: vec![constant(0.1234567), fixed("K")],
            }
        );
        let compiled =
            compile_reactions(&SemanticId("c".into()), &states, &derivatives, &reactions)
                .unwrap()
                .unwrap();
        assert_eq!(compiled.conserved, None);
        assert_eq!(
            compiled.summary(&states)["conserved_moieties"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn mass_action_writes_one_factor_alone_and_a_fractional_order_as_a_power() {
        // Synthesis consumes nothing: the flux is the forward constant itself.
        let synthesis = reaction(
            "syn",
            &[("R", 1.0)],
            ReactionRate::MassAction {
                forward: fixed("KSYN"),
                reverse: None,
            },
        );
        assert_eq!(reaction_flux(&synthesis), fixed("KSYN"));
        // A half-order consumption is a power, not a repeated factor.
        let half = reaction(
            "half",
            &[("A", -0.5), ("B", 2.0)],
            ReactionRate::MassAction {
                forward: fixed("K"),
                reverse: None,
            },
        );
        assert_eq!(
            reaction_flux(&half),
            Expression::Multiply {
                args: vec![
                    fixed("K"),
                    Expression::Pow {
                        base: Box::new(state("A")),
                        exponent: Box::new(constant(0.5)),
                    },
                ],
            }
        );
        let states = ids(&["A", "B", "R"]);
        let reactions = vec![synthesis, half];
        let derivatives: Vec<Expression> = states
            .iter()
            .map(|s| derivative_from_reactions(s, &reactions))
            .collect();
        let compiled =
            compile_reactions(&SemanticId("c".into()), &states, &derivatives, &reactions)
                .unwrap()
                .unwrap();
        assert_eq!(
            compiled.stoichiometry,
            vec![vec![0.0, -0.5], vec![0.0, 2.0], vec![1.0, 0.0]]
        );
        assert_eq!(
            compiled.reads[0],
            BTreeSet::from([SemanticId("KSYN".into())])
        );
        assert_eq!(
            compiled.reads[1],
            BTreeSet::from([SemanticId("A".into()), SemanticId("K".into())])
        );
        // 4A + B is the one conserved moiety (the synthesis column frees nothing else).
        assert_eq!(
            compiled.conserved,
            Some(vec![ConservedMoiety {
                coefficients: vec![(SemanticId("A".into()), 4.0), (SemanticId("B".into()), 1.0)],
            }])
        );
    }

    #[test]
    fn divisions_by_sums_and_powers_of_sums_are_proved_by_their_normal_forms() {
        let states = ids(&["A", "B"]);
        let sum = |a: Expression, b: Expression| Expression::Add { args: vec![a, b] };
        // Rate K * A / (V + W): the denominator is one canonical factor.
        let saturable = reaction(
            "sat",
            &[("A", -1.0)],
            expression_rate(Expression::Divide {
                numerator: Box::new(Expression::Multiply {
                    args: vec![fixed("K"), state("A")],
                }),
                denominator: Box::new(sum(fixed("V"), fixed("W"))),
            }),
        );
        // Rate (A + B)^2 * K2 and A^2 * K3: a power of a sum is expanded, of one factor kept.
        let squared = reaction(
            "sq",
            &[("B", 1.0)],
            expression_rate(Expression::Multiply {
                args: vec![
                    Expression::Pow {
                        base: Box::new(sum(state("A"), state("B"))),
                        exponent: Box::new(constant(2.0)),
                    },
                    fixed("K2"),
                ],
            }),
        );
        let single = reaction(
            "single",
            &[("B", 1.0)],
            expression_rate(Expression::Multiply {
                args: vec![
                    fixed("K3"),
                    Expression::Pow {
                        base: Box::new(state("A")),
                        exponent: Box::new(constant(2.0)),
                    },
                ],
            }),
        );
        // dA/dt = -K A / (V + W), written as a product with the reciprocal.
        let da = Expression::Negate {
            arg: Box::new(Expression::Multiply {
                args: vec![
                    state("A"),
                    fixed("K"),
                    Expression::Divide {
                        numerator: Box::new(constant(1.0)),
                        denominator: Box::new(sum(fixed("W"), fixed("V"))),
                    },
                ],
            }),
        };
        // dB/dt = K2 (A A + 2 A B + B B) + K3 A A, expanded by hand.
        let db = Expression::Add {
            args: vec![
                Expression::Multiply {
                    args: vec![
                        fixed("K2"),
                        Expression::Add {
                            args: vec![
                                Expression::Multiply {
                                    args: vec![state("A"), state("A")],
                                },
                                Expression::Multiply {
                                    args: vec![constant(2.0), state("A"), state("B")],
                                },
                                Expression::Multiply {
                                    args: vec![state("B"), state("B")],
                                },
                            ],
                        },
                    ],
                },
                Expression::Multiply {
                    args: vec![state("A"), fixed("K3"), state("A")],
                },
            ],
        };
        let reactions = vec![saturable, squared, single];
        // `V + W` and `W + V` are different canonical factors: the proof is structural.
        let error = compile_reactions(
            &SemanticId("c".into()),
            &states,
            &[da.clone(), db.clone()],
            &reactions,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("the derivative of A is not the sum"),
            "{error}"
        );
        let da = Expression::Negate {
            arg: Box::new(Expression::Multiply {
                args: vec![
                    state("A"),
                    fixed("K"),
                    Expression::Divide {
                        numerator: Box::new(constant(1.0)),
                        denominator: Box::new(sum(fixed("V"), fixed("W"))),
                    },
                ],
            }),
        };
        compile_reactions(&SemanticId("c".into()), &states, &[da, db], &reactions)
            .unwrap()
            .unwrap();
    }

    #[test]
    fn a_mismatch_names_a_constant_a_compound_factor_and_how_many_terms_were_not_shown() {
        let states = ids(&["A", "B"]);
        let reactions = vec![reaction("deg", &[("A", -1.0)], expression_rate(fixed("K")))];
        let mut args = vec![
            Expression::Negate {
                arg: Box::new(fixed("K")),
            },
            constant(5.0),
            Expression::Exp {
                arg: Box::new(state("B")),
            },
        ];
        args.extend(["P1", "P2", "P3", "P4", "P5"].map(fixed));
        let error = compile_reactions(
            &SemanticId("c".into()),
            &states,
            &[Expression::Add { args }, constant(0.0)],
            &reactions,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "derivative minus N v has the terms [5, 1 * {\"arg\":{\"id\":\"B\",\"op\":\"state\"},\
                 \"op\":\"exp\"}, 1 * fixed(P1), 1 * fixed(P2), 1 * fixed(P3), 1 * fixed(P4)] and 1 \
                 more."
            ),
            "{error}"
        );
    }

    #[test]
    fn a_derivative_past_the_term_budget_is_refused_as_too_large() {
        let states = ids(&["A"]);
        let reactions = vec![reaction("deg", &[("A", -1.0)], expression_rate(fixed("K")))];
        // Five sums of six distinct factors multiply out to 6^5 = 7776 monomials.
        let factors: Vec<Expression> = (0..5)
            .map(|f| Expression::Add {
                args: (0..6).map(|t| fixed(&format!("P{f}_{t}"))).collect(),
            })
            .collect();
        let error = compile_reactions(
            &SemanticId("big".into()),
            &states,
            &[Expression::Multiply { args: factors }],
            &reactions,
        )
        .unwrap_err();
        assert!(matches!(error, MantraError::Unsupported(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            MantraError::Unsupported(
                "generic_ode big: the derivative of A is too large for the structural proof \
                 against its reactions (more than 4096 terms after expansion)"
                    .into()
            )
            .to_string()
        );
    }

    #[test]
    fn duplicate_empty_and_one_sided_reversible_reactions_are_refused_by_name() {
        let states = ids(&["A", "B"]);
        let derivatives = vec![constant(0.0); 2];
        let degrade = reaction("r", &[("A", -1.0)], expression_rate(fixed("K")));
        let refused = |reactions: Vec<Reaction>| {
            compile_reactions(&SemanticId("c".into()), &states, &derivatives, &reactions)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            refused(vec![degrade.clone(), degrade.clone()]),
            MantraError::Validation("generic_ode c: duplicate reaction r".into()).to_string()
        );
        assert_eq!(
            refused(vec![reaction("e", &[], expression_rate(fixed("K")))]),
            MantraError::Validation("generic_ode c reaction e: declares no stoichiometry".into())
                .to_string()
        );
        let one_sided = reaction(
            "rev",
            &[("A", -1.0)],
            ReactionRate::MassAction {
                forward: fixed("KF"),
                reverse: Some(fixed("KR")),
            },
        );
        assert_eq!(
            refused(vec![one_sided]),
            MantraError::Validation(
                "generic_ode c reaction rev: a reverse mass-action constant needs both consumed \
                 and produced species"
                    .into()
            )
            .to_string()
        );
        // A volume read through a list (a product) is walked: a state inside it is refused, a
        // constant volume is not.
        let mut through_list = degrade.clone();
        through_list.basis = ReactionBasis::Concentration {
            volume: Expression::Multiply {
                args: vec![fixed("V"), state("B")],
            },
        };
        assert!(refused(vec![through_list]).contains("time-varying volume"));
        let mut scaled = reaction(
            "r",
            &[("A", -1.0)],
            ReactionRate::MassAction {
                forward: fixed("K"),
                reverse: None,
            },
        );
        scaled.basis = ReactionBasis::Concentration {
            volume: Expression::Multiply {
                args: vec![fixed("V"), constant(2.0)],
            },
        };
        let derivatives: Vec<Expression> = states
            .iter()
            .map(|s| derivative_from_reactions(s, std::slice::from_ref(&scaled)))
            .collect();
        let compiled = compile_reactions(&SemanticId("c".into()), &states, &derivatives, &[scaled])
            .unwrap()
            .unwrap();
        // The flux V * 2 * K * (A / (V * 2)) is K * A.
        let flux = normal_form(&compiled.fluxes[0]).unwrap();
        let expected = normal_form(&Expression::Multiply {
            args: vec![fixed("K"), state("A")],
        })
        .unwrap();
        assert!(flux.difference(&expected).is_empty());
    }
}
