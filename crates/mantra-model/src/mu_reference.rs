//! Which individual parameters are mu-referenced (issue #307): `g(P_i) = g(theta) + eta_j + r_i`,
//! with `g` the chart of `theta`'s domain, `eta_j` one subject-level effect and `r_i` terms that read
//! neither. Where it holds, `theta` enters the complete-data likelihood only through the prior of
//! `phi_i = g(theta) + eta_j`, so an EM M-step updates it in closed form
//! (`docs/iterative-two-stage.md`).
//!
//! The decomposition has two sources, and nothing else decides it:
//!
//! - **declared**: a `bounded_variability` declaration (issue #109) states it, and its desugaring
//!   emits a [`DeclaredMuReference`] at the one site where it expands the declaration;
//! - **proved**: a structural rewrite of a hand-written expression, on the pattern of
//!   `affine_state.rs` (issue #139): `theta * exp(S)` and `exp(ln theta + S)` on a positive
//!   `theta`, `theta + S` on a real one, with `S` a sum holding the effect once.
//!
//! Either is then held to the plan-wide rule that `theta` and `eta_j` are read nowhere else: no
//! other expression, component field, likelihood field or declaration outside their own
//! declarations names them. Ids are compared, never names' spellings.

use std::collections::BTreeSet;

use mantra_types::math;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    BoundedVariabilityForm, Expression, ParameterDomain, ParameterRole, ScientificModel, SemanticId,
};

/// The chart `g` of a mu-referenced population parameter's domain, on which the effect is added.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MuChart {
    /// `g(theta) = theta` (a `real` domain).
    Identity,
    /// `g(theta) = ln theta` (a `positive` domain).
    Log,
    /// `g(theta) = ln(theta - lower)` (a `greater_than` domain).
    ShiftedLog { lower: f64 },
    /// `g(theta) = ln((theta - lower) / (upper - theta))` (a `bounded` domain).
    Logit { lower: f64, upper: f64 },
    /// `g(theta) = ln(upper - theta)` (a `less_than` domain). The effect enters with a minus sign
    /// on the parameter (`P = upper - (upper - theta) exp(S)`), and with a plus sign on `g`.
    ReflectedLog { upper: f64 },
}

impl MuChart {
    /// `g(theta)`.
    pub fn forward(&self, theta: f64) -> f64 {
        match *self {
            Self::Identity => theta,
            Self::Log => math::ln(theta),
            Self::ShiftedLog { lower } => math::ln(theta - lower),
            Self::Logit { lower, upper } => math::ln((theta - lower) / (upper - theta)),
            Self::ReflectedLog { upper } => math::ln(upper - theta),
        }
    }

    /// `g^-1(c)`.
    pub fn inverse(&self, c: f64) -> f64 {
        match *self {
            Self::Identity => c,
            Self::Log => math::exp(c),
            Self::ShiftedLog { lower } => lower + math::exp(c),
            Self::Logit { lower, upper } => {
                // `lower + (upper - lower) expit(c)`, written so a large |c| rounds to a bound's
                // neighbourhood rather than overflowing.
                let e = math::exp(-c.abs());
                let expit = if c >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                };
                lower + (upper - lower) * expit
            }
            Self::ReflectedLog { upper } => upper - math::exp(c),
        }
    }
}

/// Where a mu-reference comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MuReferenceSource {
    /// A `bounded_variability` declaration states it.
    Declared { declaration: SemanticId },
    /// The individual parameter's expression was proved to have the form.
    Proved,
}

/// One mu-referenced individual parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MuReference {
    /// The individual parameter `P`.
    pub parameter: SemanticId,
    /// Its population parameter `theta`.
    pub population: SemanticId,
    /// The one subject-level effect added on `g`.
    pub effect: SemanticId,
    pub chart: MuChart,
    pub source: MuReferenceSource,
    /// Terms `beta * x` added on the chart, each with a coefficient read nowhere else and a
    /// data-only regressor: what joins the closed form's regression when the regressor is
    /// constant within each subject (the fit decides that on the bound plan). Data-only terms with
    /// no coefficient (a fixed allometric adjustment such as `(WT/70)^0.75`) are known offsets and
    /// are not listed; a term of any other shape leaves its parameters to the surrogate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate_terms: Vec<MuCovariateTerm>,
}

/// One covariate term of a mu-referenced parameter: `coefficient * regressor` on its chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MuCovariateTerm {
    pub coefficient: SemanticId,
    /// A data-only expression (constants and covariates).
    #[schemars(with = "serde_json::Value")]
    pub regressor: Expression,
}

/// Why an individual parameter that reads a random effect is not mu-referenced. Every such
/// parameter's population and effects are moved by the surrogate's conditional-maximization step
/// instead.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NotMuReferencedReason {
    /// The expression is not one of the proved forms.
    FormNotRecognized,
    /// More than one random effect enters it.
    SeveralRandomEffects { effects: Vec<SemanticId> },
    /// Its effect is read through a declared transform, so it does not enter additively.
    TransformedEffect { effect: SemanticId },
    /// Its effect is not a subject-level effect.
    NotSubjectLevel { effect: SemanticId },
    /// The chart its form adds the effect on is not its population parameter's domain's chart.
    DomainChart { population: SemanticId },
    /// Its population parameter is not a structural parameter.
    PopulationNotStructural { population: SemanticId },
    /// Its population parameter is read outside this individual parameter.
    PopulationReadElsewhere { population: SemanticId },
    /// Its effect is read outside this individual parameter.
    EffectReadElsewhere { effect: SemanticId },
    /// Another parameter that reads the same population parameter or effect claims it too.
    Shared,
    /// Its population parameter is the dependent of a parameter relation (issue #98): it is no
    /// coordinate, so no closed-form step can move it.
    RelationDependent { population: SemanticId },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotMuReferenced {
    pub parameter: SemanticId,
    pub reason: NotMuReferencedReason,
}

/// The plan's mu-reference analysis: every individual parameter that reads a subject-level random
/// effect is either referenced or not, with its reason.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MuReferenceAnalysis {
    pub referenced: Vec<MuReference>,
    pub not_referenced: Vec<NotMuReferenced>,
}

impl MuReferenceAnalysis {
    /// The mu-reference of `parameter`'s population parameter, if any.
    pub fn of_population(&self, population: &SemanticId) -> Option<&MuReference> {
        self.referenced.iter().find(|r| r.population == *population)
    }
}

/// What a `bounded_variability` desugaring states about the declaration it expanded: emitted at
/// that one site (`ScientificModel::desugar_bounded_variability`), never re-derived from the
/// expression it wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct DeclaredMuReference {
    pub declaration: SemanticId,
    pub parameter: SemanticId,
    pub population: SemanticId,
    pub form: BoundedVariabilityForm,
    pub domain: ParameterDomain,
    pub effects: Vec<SemanticId>,
    /// The declaration's chart terms, which must read neither the population parameter nor the
    /// effect.
    pub chart_terms: Vec<Expression>,
}

fn chart_of_declared(form: BoundedVariabilityForm, domain: ParameterDomain) -> Option<MuChart> {
    match (form, domain) {
        (BoundedVariabilityForm::Additive, ParameterDomain::Real) => Some(MuChart::Identity),
        (BoundedVariabilityForm::Exponential, ParameterDomain::Positive) => Some(MuChart::Log),
        (BoundedVariabilityForm::Exponential, ParameterDomain::GreaterThan { lower }) => {
            Some(MuChart::ShiftedLog { lower })
        }
        (BoundedVariabilityForm::InverseLogit, ParameterDomain::Bounded { lower, upper }) => {
            Some(MuChart::Logit { lower, upper })
        }
        (BoundedVariabilityForm::ReflectedExponential, ParameterDomain::LessThan { upper }) => {
            Some(MuChart::ReflectedLog { upper })
        }
        _ => None,
    }
}

/// The ids an expression reads through leaves of kind `op`.
fn leaf_ids(expression: &Expression, op: &str) -> BTreeSet<SemanticId> {
    crate::expression_leaf_ids(expression, op)
}

fn reads(expression: &Expression, id: &SemanticId) -> bool {
    leaf_ids(expression, "fixed").contains(id)
        || leaf_ids(expression, "random_effect").contains(id)
        || leaf_ids(expression, "transformed_random_effect").contains(id)
}

/// The summands of `expression` read as a sum (an `add` node's arguments, or the expression itself).
fn summands(expression: &Expression) -> Vec<&Expression> {
    match expression {
        Expression::Add { args } => args.iter().collect(),
        other => vec![other],
    }
}

/// A proved form: the population parameter and the chart its effect is added on.
struct ProvedForm {
    population: SemanticId,
    chart_kind: ProvedChart,
}

#[derive(Clone, Copy)]
enum ProvedChart {
    Identity,
    Log,
}

/// Whether `sum`, read as a sum, holds `effect` as exactly one bare summand and nothing else that
/// reads it or `population`.
fn sum_holds_effect_once(
    sum: &[&Expression],
    effect: &SemanticId,
    population: &SemanticId,
) -> bool {
    let mut bare = 0;
    for term in sum {
        match term {
            Expression::RandomEffect { id } if id == effect => bare += 1,
            other => {
                if reads(other, effect) || reads(other, population) {
                    return false;
                }
            }
        }
    }
    bare == 1
}

/// The structural proof over one expression with exactly one random effect `effect`.
fn prove(expression: &Expression, effect: &SemanticId) -> Option<ProvedForm> {
    // `theta + S` (identity chart).
    if let Expression::Add { args } = expression {
        let fixed_bare: Vec<&SemanticId> = args
            .iter()
            .filter_map(|a| match a {
                Expression::Fixed { id } => Some(id),
                _ => None,
            })
            .collect();
        for population in fixed_bare {
            let rest: Vec<&Expression> = args
                .iter()
                .filter(|a| !matches!(a, Expression::Fixed { id } if id == population))
                .collect();
            let once = args
                .iter()
                .filter(|a| matches!(a, Expression::Fixed { id } if id == population))
                .count()
                == 1;
            if once && sum_holds_effect_once(&rest, effect, population) {
                return Some(ProvedForm {
                    population: population.clone(),
                    chart_kind: ProvedChart::Identity,
                });
            }
        }
    }
    // `theta * exp(S) * F` (log chart), every other factor reading neither.
    if let Expression::Multiply { args } = expression {
        let fixed_bare: Vec<&SemanticId> = args
            .iter()
            .filter_map(|a| match a {
                Expression::Fixed { id } => Some(id),
                _ => None,
            })
            .collect();
        for population in fixed_bare {
            let mut theta_factors = 0;
            let mut exp_factors = 0;
            let mut clean = true;
            for factor in args {
                match factor {
                    Expression::Fixed { id } if id == population => theta_factors += 1,
                    Expression::Exp { arg } if reads(arg, effect) => {
                        if sum_holds_effect_once(&summands(arg), effect, population) {
                            exp_factors += 1;
                        } else {
                            clean = false;
                        }
                    }
                    other => {
                        if reads(other, effect) || reads(other, population) {
                            clean = false;
                        }
                    }
                }
            }
            if clean && theta_factors == 1 && exp_factors == 1 {
                return Some(ProvedForm {
                    population: population.clone(),
                    chart_kind: ProvedChart::Log,
                });
            }
        }
    }
    // `exp(ln theta + S)` (log chart).
    if let Expression::Exp { arg } = expression {
        let sum = summands(arg);
        for term in &sum {
            if let Expression::Log { arg: inner } = term {
                if let Expression::Fixed { id: population } = inner.as_ref() {
                    let rest: Vec<&Expression> = sum
                        .iter()
                        .filter(|t| !std::ptr::eq(**t, *term))
                        .copied()
                        .collect();
                    if sum_holds_effect_once(&rest, effect, population) {
                        return Some(ProvedForm {
                            population: population.clone(),
                            chart_kind: ProvedChart::Log,
                        });
                    }
                }
            }
        }
    }
    None
}

/// The population parameter whose value `expression` spreads by `effect` on the parameter's own
/// chart, everything else on that chart being a covariate's term or another random effect (issue
/// #508): `theta exp(eta)` or `theta + eta`, with `theta`'s domain the matching one. What a report
/// of one effect's spread may then call the spread of `theta`. A constant factor or an estimated
/// one makes the law another one than `theta`'s, and gives `None`. Unlike a mu-reference, `theta`
/// and `effect` may be read elsewhere: nothing is moved here.
pub fn spread_population(
    model: &ScientificModel,
    expression: &Expression,
    effect: &SemanticId,
) -> Option<SemanticId> {
    let form = prove(expression, effect)?;
    let domain = model
        .parameters
        .iter()
        .find(|p| p.id == form.population)?
        .domain;
    if !matches!(
        (form.chart_kind, domain),
        (ProvedChart::Identity, ParameterDomain::Real)
            | (ProvedChart::Log, ParameterDomain::Positive)
    ) {
        return None;
    }
    let is_population =
        |e: &Expression| matches!(e, Expression::Fixed { id } if *id == form.population);
    let by_covariate = |e: &Expression| {
        [
            "covariate",
            "categorical_covariate_equals",
            "has_covariate_occurred",
        ]
        .iter()
        .any(|op| !leaf_ids(e, op).is_empty())
    };
    // Another effect is zero at its mode unless a transform moves its zero.
    let transformed = |id: &SemanticId| {
        id != effect
            && model
                .random_effect_transforms
                .iter()
                .any(|t| t.effect == *id)
    };
    let zero_on_chart = |e: &Expression| {
        matches!(e, Expression::RandomEffect { id } if !transformed(id))
            || by_covariate(e)
            || matches!(e, Expression::Log { arg } if is_population(arg))
    };
    let clean = match expression {
        Expression::Add { args } => args.iter().all(|a| is_population(a) || zero_on_chart(a)),
        Expression::Multiply { args } => args.iter().all(|a| match a {
            Expression::Exp { arg } => summands(arg).into_iter().all(zero_on_chart),
            other => is_population(other) || by_covariate(other),
        }),
        Expression::Exp { arg } => summands(arg).into_iter().all(zero_on_chart),
        _ => false,
    };
    clean.then_some(form.population)
}

/// An individual parameter that reads no random effect and is its population parameter on a chart:
/// `theta` itself, `theta * F` (log chart) or `theta + F` (identity chart) with `F` data-only. A
/// PostRe bank axis on such a parameter (issue #318) moves every subject's value of it, so a
/// candidate map `g(theta) + sum beta f(x_i)` is exactly that subject's term under the candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedLocation {
    pub parameter: SemanticId,
    pub population: SemanticId,
    pub chart: MuChart,
}

/// Proves `parameter` a [`FixedLocation`] of `desugared`, or names why it is not one: it reads a
/// random effect, its expression is not one of the forms, its population parameter is not a
/// structural one of a `real` (identity) or `positive` (log) domain, or that parameter is read
/// anywhere else or is a relation's dependent.
pub fn fixed_location(
    desugared: &ScientificModel,
    parameter: &SemanticId,
    relation_dependents: &BTreeSet<SemanticId>,
) -> std::result::Result<FixedLocation, String> {
    let Some(individual) = desugared
        .individual_parameters
        .iter()
        .find(|p| &p.id == parameter)
    else {
        return Err(format!("`{}` is not an individual parameter", parameter.0));
    };
    let expression = &individual.expression;
    if !leaf_ids(expression, "random_effect").is_empty()
        || !leaf_ids(expression, "transformed_random_effect").is_empty()
    {
        return Err(format!(
            "`{}` reads a random effect (a mu-referenced axis, not a fixed location)",
            parameter.0
        ));
    }
    // `theta`, or one bare `theta` among data-only summands or factors.
    let (population, additive) = match expression {
        Expression::Fixed { id } => (id.clone(), None),
        Expression::Add { args } | Expression::Multiply { args } => {
            let bare: Vec<&SemanticId> = args
                .iter()
                .filter_map(|a| match a {
                    Expression::Fixed { id } => Some(id),
                    _ => None,
                })
                .collect();
            let [population] = bare.as_slice() else {
                return Err(format!(
                    "`{}` is not theta, theta * F or theta + F with F data-only",
                    parameter.0
                ));
            };
            let rest_data_only = args
                .iter()
                .filter(|a| !matches!(a, Expression::Fixed { id } if id == *population))
                .all(is_data_only);
            if !rest_data_only {
                return Err(format!(
                    "`{}`: a factor or summand beside `{}` is not data-only",
                    parameter.0, population.0
                ));
            }
            (
                (*population).clone(),
                Some(matches!(expression, Expression::Add { .. })),
            )
        }
        _ => {
            return Err(format!(
                "`{}` is not theta, theta * F or theta + F with F data-only",
                parameter.0
            ))
        }
    };
    let Some(declared) = desugared.parameters.iter().find(|p| p.id == population) else {
        return Err(format!("`{}` is not a declared parameter", population.0));
    };
    if declared.role != ParameterRole::Structural {
        return Err(format!("`{}` is not a structural parameter", population.0));
    }
    if relation_dependents.contains(&population) {
        return Err(format!(
            "`{}` is a parameter relation's dependent",
            population.0
        ));
    }
    let chart = match (declared.domain, additive) {
        (ParameterDomain::Real, None | Some(true)) => MuChart::Identity,
        (ParameterDomain::Positive, None | Some(false)) => MuChart::Log,
        _ => {
            return Err(format!(
                "`{}`'s domain does not match its form (theta + F on a real domain, theta * F on a \
                 positive one)",
                population.0
            ))
        }
    };
    let written = serde_json::to_value(desugared).unwrap_or(Value::Null);
    if read_elsewhere(&written, &population.0, parameter) > 0 {
        return Err(format!(
            "`{}` is read outside `{}`",
            population.0, parameter.0
        ));
    }
    Ok(FixedLocation {
        parameter: parameter.clone(),
        population,
        chart,
    })
}

/// The leaf kinds a data-only expression may not read: parameters, effects, states and every
/// record-level leaf.
const NOT_DATA: [&str; 22] = [
    "fixed",
    "random_effect",
    "transformed_random_effect",
    "individual",
    "state",
    "prediction",
    "observation",
    "lloq",
    "uloq",
    "lag",
    "has_lag",
    "dt",
    "summary",
    "has_summary",
    "record_value",
    "has_record_value",
    "has_covariate_occurred",
    "categorical_covariate_equals",
    "mixture_class_equals",
    "omega",
    "sigma",
    // The event time varies within a subject (issue #303): a term reading it is never a
    // subject-constant covariate term of the mu.
    "time",
];

fn reads_any_op(value: &Value, ops: &[&str]) -> bool {
    match value {
        Value::Object(object) => {
            object
                .get("op")
                .and_then(Value::as_str)
                .is_some_and(|op| ops.contains(&op))
                || object.values().any(|v| reads_any_op(v, ops))
        }
        Value::Array(items) => items.iter().any(|v| reads_any_op(v, ops)),
        _ => false,
    }
}

/// Whether `expression` reads only constants and covariates.
pub fn is_data_only(expression: &Expression) -> bool {
    serde_json::to_value(expression).is_ok_and(|value| !reads_any_op(&value, &NOT_DATA))
}

/// The value of a data-only expression (`is_data_only`) at one subject's resolved covariates.
pub fn evaluate_data_expression(
    expression: &Expression,
    covariates: &std::collections::BTreeMap<SemanticId, f64>,
) -> mantra_types::Result<f64> {
    if !is_data_only(expression) {
        return Err(mantra_types::MantraError::Validation(
            "a regressor reads something other than constants and covariates".into(),
        ));
    }
    crate::evaluate_expression(
        expression,
        &std::collections::BTreeMap::new(),
        covariates,
        &std::collections::BTreeMap::new(),
        &mut std::collections::BTreeMap::new(),
        &mut BTreeSet::new(),
        None,
    )
}

/// The covariates a data-only expression reads.
pub fn covariates_read(expression: &Expression) -> BTreeSet<SemanticId> {
    leaf_ids(expression, "covariate")
}

/// What one summand on a chart is.
enum Summand {
    /// `beta * x` with `x` data-only.
    Term(MuCovariateTerm),
    /// Data only: a known offset.
    Offset,
    /// Anything else.
    Other,
}

fn product(mut factors: Vec<Expression>) -> Expression {
    if factors.len() == 1 {
        factors.remove(0)
    } else {
        Expression::Multiply { args: factors }
    }
}

fn classify(summand: &Expression) -> Summand {
    if is_data_only(summand) {
        return Summand::Offset;
    }
    if let Expression::Multiply { args } = summand {
        let coefficients: Vec<&SemanticId> = args
            .iter()
            .filter_map(|a| match a {
                Expression::Fixed { id } => Some(id),
                _ => None,
            })
            .collect();
        let rest: Vec<Expression> = args
            .iter()
            .filter(|a| !matches!(a, Expression::Fixed { .. }))
            .cloned()
            .collect();
        if coefficients.len() == 1 && !rest.is_empty() && rest.iter().all(is_data_only) {
            return Summand::Term(MuCovariateTerm {
                coefficient: coefficients[0].clone(),
                regressor: product(rest),
            });
        }
    }
    Summand::Other
}

/// The covariate terms of a parameter's chart value: the summands of `S` and, on the log chart,
/// the other factors of the product (`x^beta` is `beta ln x` on the chart).
fn covariate_terms(
    expression: &Expression,
    declared: Option<&DeclaredMuReference>,
    population: &SemanticId,
    effect: &SemanticId,
) -> Vec<MuCovariateTerm> {
    let mut terms = Vec::new();
    let take = |summand: &Expression, terms: &mut Vec<MuCovariateTerm>| {
        if let Summand::Term(term) = classify(summand) {
            terms.push(term);
        }
    };
    let is_effect = |e: &Expression| matches!(e, Expression::RandomEffect { id } if id == effect);
    let is_population = |e: &Expression| matches!(e, Expression::Fixed { id } if id == population);
    if let Some(declaration) = declared {
        for term in &declaration.chart_terms {
            take(term, &mut terms);
        }
        return terms;
    }
    match expression {
        Expression::Add { args } => {
            for summand in args.iter().filter(|a| !is_effect(a) && !is_population(a)) {
                take(summand, &mut terms);
            }
        }
        Expression::Multiply { args } => {
            for factor in args.iter().filter(|a| !is_population(a)) {
                match factor {
                    Expression::Exp { arg } => {
                        for summand in summands(arg).into_iter().filter(|a| !is_effect(a)) {
                            take(summand, &mut terms);
                        }
                    }
                    Expression::Pow { base, exponent } => {
                        if let Expression::Fixed { id } = exponent.as_ref() {
                            if is_data_only(base) {
                                terms.push(MuCovariateTerm {
                                    coefficient: id.clone(),
                                    regressor: Expression::Log { arg: base.clone() },
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Expression::Exp { arg } => {
            for summand in summands(arg).into_iter().filter(|a| {
                !is_effect(a) && !matches!(a, Expression::Log { arg } if is_population(arg))
            }) {
                take(summand, &mut terms);
            }
        }
        _ => {}
    }
    terms
}

/// Every occurrence of `id` in `value`: a leaf `{"op": .., "id": id}` or any string equal to it.
fn occurrences(value: &Value, id: &str) -> usize {
    match value {
        Value::String(s) => usize::from(s == id),
        Value::Array(items) => items.iter().map(|v| occurrences(v, id)).sum(),
        Value::Object(object) => object.values().map(|v| occurrences(v, id)).sum(),
        _ => 0,
    }
}

/// How many times `id` is named in `model` outside its own declarations (`parameters`,
/// `random_effects`, `bounded_variability`) and outside the individual parameter `except`.
fn read_elsewhere(model: &Value, id: &str, except: &SemanticId) -> usize {
    let Value::Object(object) = model else {
        return 0;
    };
    object
        .iter()
        .map(|(key, value)| match key.as_str() {
            "parameters" | "random_effects" | "bounded_variability" | "id" => 0,
            "individual_parameters" => value
                .as_array()
                .into_iter()
                .flatten()
                .filter(|parameter| parameter["id"].as_str() != Some(except.0.as_str()))
                .map(|parameter| occurrences(parameter, id))
                .sum(),
            _ => occurrences(value, id),
        })
        .sum()
}

/// The mu-reference analysis of a fully desugared model, with the declarations its
/// `bounded_variability` pass emitted.
pub(crate) fn analyze(
    desugared: &ScientificModel,
    declared: &[DeclaredMuReference],
    relation_dependents: &BTreeSet<SemanticId>,
) -> MuReferenceAnalysis {
    let subject_effects: BTreeSet<SemanticId> = desugared
        .random_effects
        .iter()
        .filter(|block| block.level.is_subject())
        .flat_map(|block| block.effects.iter().cloned())
        .collect();
    let transformed: BTreeSet<SemanticId> = desugared
        .random_effect_transforms
        .iter()
        .map(|t| t.effect.clone())
        .collect();
    let written = serde_json::to_value(desugared).unwrap_or(Value::Null);

    let mut candidates: Vec<Result<MuReference, NotMuReferenced>> = Vec::new();
    for parameter in &desugared.individual_parameters {
        let not = |reason| {
            Err(NotMuReferenced {
                parameter: parameter.id.clone(),
                reason,
            })
        };
        let declaration = declared.iter().find(|d| d.parameter == parameter.id);
        let effects: Vec<SemanticId> = match declaration {
            Some(d) => d.effects.clone(),
            None => {
                let mut all: BTreeSet<SemanticId> =
                    leaf_ids(&parameter.expression, "random_effect");
                all.extend(leaf_ids(&parameter.expression, "transformed_random_effect"));
                all.into_iter().collect()
            }
        };
        if effects.is_empty() {
            continue;
        }
        if effects.len() > 1 {
            candidates.push(not(NotMuReferencedReason::SeveralRandomEffects { effects }));
            continue;
        }
        let effect = effects[0].clone();
        if !subject_effects.contains(&effect) {
            candidates.push(not(NotMuReferencedReason::NotSubjectLevel { effect }));
            continue;
        }
        if transformed.contains(&effect) {
            candidates.push(not(NotMuReferencedReason::TransformedEffect { effect }));
            continue;
        }
        let (population, chart, source) = match declaration {
            Some(d) if relation_dependents.contains(&d.population) => {
                candidates.push(not(NotMuReferencedReason::RelationDependent {
                    population: d.population.clone(),
                }));
                continue;
            }
            Some(d) => {
                let Some(chart) = chart_of_declared(d.form, d.domain) else {
                    candidates.push(not(NotMuReferencedReason::DomainChart {
                        population: d.population.clone(),
                    }));
                    continue;
                };
                if d.chart_terms
                    .iter()
                    .any(|t| reads(t, &d.population) || reads(t, &effect))
                {
                    candidates.push(not(NotMuReferencedReason::FormNotRecognized));
                    continue;
                }
                (
                    d.population.clone(),
                    chart,
                    MuReferenceSource::Declared {
                        declaration: d.declaration.clone(),
                    },
                )
            }
            None => {
                let Some(form) = prove(&parameter.expression, &effect) else {
                    candidates.push(not(NotMuReferencedReason::FormNotRecognized));
                    continue;
                };
                let domain = desugared
                    .parameters
                    .iter()
                    .find(|p| p.id == form.population)
                    .map(|p| p.domain);
                let chart = match (form.chart_kind, domain) {
                    (ProvedChart::Identity, Some(ParameterDomain::Real)) => MuChart::Identity,
                    (ProvedChart::Log, Some(ParameterDomain::Positive)) => MuChart::Log,
                    _ => {
                        candidates.push(not(NotMuReferencedReason::DomainChart {
                            population: form.population,
                        }));
                        continue;
                    }
                };
                (form.population, chart, MuReferenceSource::Proved)
            }
        };
        let structural = desugared
            .parameters
            .iter()
            .any(|p| p.id == population && p.role == ParameterRole::Structural);
        if !structural {
            candidates.push(not(NotMuReferencedReason::PopulationNotStructural {
                population,
            }));
            continue;
        }
        if read_elsewhere(&written, &population.0, &parameter.id) > 0 {
            candidates.push(not(NotMuReferencedReason::PopulationReadElsewhere {
                population,
            }));
            continue;
        }
        if read_elsewhere(&written, &effect.0, &parameter.id) > 0 {
            candidates.push(not(NotMuReferencedReason::EffectReadElsewhere { effect }));
            continue;
        }
        // A coefficient read anywhere but this one term (another parameter, another term, a
        // likelihood) is not this parameter's: it stays with the surrogate.
        let mut covariate_terms =
            covariate_terms(&parameter.expression, declaration, &population, &effect);
        let counts: Vec<usize> = covariate_terms
            .iter()
            .map(|t| {
                covariate_terms
                    .iter()
                    .filter(|u| u.coefficient == t.coefficient)
                    .count()
            })
            .collect();
        let mut kept = Vec::new();
        for (term, count) in covariate_terms.drain(..).zip(counts) {
            let structural = desugared
                .parameters
                .iter()
                .any(|p| p.id == term.coefficient && p.role == ParameterRole::Structural);
            if count == 1
                && structural
                && read_elsewhere(&written, &term.coefficient.0, &parameter.id) == 0
            {
                kept.push(term);
            }
        }
        candidates.push(Ok(MuReference {
            parameter: parameter.id.clone(),
            population,
            effect,
            chart,
            source,
            covariate_terms: kept,
        }));
    }

    // A population parameter or effect two candidates claim is nobody's (the read-elsewhere rule
    // already refuses it; this keeps the analysis a function, whatever the order).
    let claimed = |pick: fn(&MuReference) -> &SemanticId| {
        let mut seen: BTreeSet<SemanticId> = BTreeSet::new();
        let mut shared: BTreeSet<SemanticId> = BTreeSet::new();
        for reference in candidates.iter().flatten() {
            if !seen.insert(pick(reference).clone()) {
                shared.insert(pick(reference).clone());
            }
        }
        shared
    };
    let shared_population = claimed(|r| &r.population);
    let shared_effect = claimed(|r| &r.effect);
    let mut analysis = MuReferenceAnalysis::default();
    for candidate in candidates {
        match candidate {
            Ok(reference)
                if shared_population.contains(&reference.population)
                    || shared_effect.contains(&reference.effect) =>
            {
                analysis.not_referenced.push(NotMuReferenced {
                    parameter: reference.parameter,
                    reason: NotMuReferencedReason::Shared,
                })
            }
            Ok(reference) => analysis.referenced.push(reference),
            Err(not) => analysis.not_referenced.push(not),
        }
    }
    analysis
}

/// `value` with every read of a mixture's class taken at `class`: a `select` on the class is its
/// chosen branch, and any other `mixture_class_equals` leaf its value. `value` holds a model whose
/// class sugar is desugared.
fn at_class(value: Value, class: &str) -> Value {
    let indicator = |leaf: &Value| -> Option<bool> {
        (leaf["op"].as_str() == Some("mixture_class_equals"))
            .then(|| leaf["class"].as_str() == Some(class))
    };
    if let Some(is_class) = indicator(&value) {
        return serde_json::json!({"op": "constant", "value": if is_class { 1.0 } else { 0.0 }});
    }
    match value {
        Value::Object(mut object) => {
            // What `mixture_select` and `mixture_condition` desugar to: `class_equals == 1`.
            let chosen = (object.get("op").and_then(Value::as_str) == Some("select")
                && object.get("cmp").and_then(Value::as_str) == Some("eq")
                && object.get("rhs").is_some_and(|rhs| {
                    rhs["op"].as_str() == Some("constant") && rhs["value"].as_f64() == Some(1.0)
                }))
            .then(|| object.get("lhs").and_then(indicator))
            .flatten();
            if let Some(is_class) = chosen {
                let branch = if is_class { "then" } else { "otherwise" };
                if let Some(branch) = object.remove(branch) {
                    return at_class(branch, class);
                }
            }
            let mut object: serde_json::Map<String, Value> = object
                .into_iter()
                .map(|(key, field)| (key, at_class(field, class)))
                .collect();
            // A chosen sum inside a sum is part of it, and a product inside a product.
            let op = object.get("op").and_then(Value::as_str).map(str::to_owned);
            if let (Some(op @ ("add" | "multiply")), Some(Value::Array(args))) =
                (op.as_deref(), object.get_mut("args"))
            {
                *args = std::mem::take(args)
                    .into_iter()
                    .flat_map(|arg| match arg {
                        Value::Object(mut inner)
                            if inner.get("op").and_then(Value::as_str) == Some(op) =>
                        {
                            match inner.remove("args") {
                                Some(Value::Array(args)) => args,
                                _ => Vec::new(),
                            }
                        }
                        other => vec![other],
                    })
                    .collect();
            }
            Value::Object(object)
        }
        Value::Array(items) => {
            Value::Array(items.into_iter().map(|v| at_class(v, class)).collect())
        }
        other => other,
    }
}

/// Whether `model` names `id` anywhere but in its parameters' declarations.
fn is_read(model: &Value, id: &str) -> bool {
    model.as_object().is_some_and(|object| {
        object
            .iter()
            .filter(|(key, _)| !matches!(key.as_str(), "parameters" | "id"))
            .any(|(_, value)| occurrences(value, id) > 0)
    })
}

/// The mu-references of each class of `model`'s population mixture, in the classes' order; empty
/// without one (issue #308).
///
/// Within a class every read of the class is a constant, so `CL = select(class, CL_1, CL_2) *
/// exp(eta)` is `CL_1 * exp(eta)` in one class and `CL_2 * exp(eta)` in the other, each a
/// mu-reference. A complete-data maximization sums over the classes, so a population parameter is
/// kept only where **every** class either references it, by the same effect, or reads it nowhere;
/// one that some class reads any other way is in no class's list. So is a covariate term's
/// coefficient. A parameter kept in one class and absent from another has no part in the other's
/// likelihood.
pub fn by_mixture_class(model: &ScientificModel) -> mantra_types::Result<Vec<MuReferenceAnalysis>> {
    let desugared = model
        .desugar_gauss_hermite_cohort()?
        .desugar_condition_sugar()?;
    let Some(mixture) = &desugared.population_mixture else {
        return Ok(Vec::new());
    };
    let relations = crate::parameter_relations::resolve_parameter_relations(model)?;
    let dependents = crate::parameter_relations::relation_dependents(model);
    let serialization =
        |e: serde_json::Error| mantra_types::MantraError::Serialization(e.to_string());
    let written = serde_json::to_value(&desugared).map_err(serialization)?;
    let mut classes = Vec::with_capacity(mixture.classes.len());
    for class in &mixture.classes {
        let resolved: ScientificModel =
            serde_json::from_value(at_class(written.clone(), &class.id.0))
                .map_err(serialization)?;
        let (bounded, declared) = resolved.desugar_bounded_variability()?;
        let lowered = bounded.desugar_random_effect_transforms()?;
        let lowered = crate::parameter_relations::lower_structural_relations(&lowered, &relations)?;
        let lowered = crate::parameter_relations::lower_effect_relations(&lowered, &relations)?;
        let analysis = analyze(&lowered, &declared, &dependents);
        classes.push((
            serde_json::to_value(&lowered).map_err(serialization)?,
            analysis,
        ));
    }
    let term_effect = |analysis: &MuReferenceAnalysis, id: &SemanticId| {
        analysis
            .referenced
            .iter()
            .find(|r| r.covariate_terms.iter().any(|t| t.coefficient == *id))
            .map(|r| r.effect.clone())
    };
    // One effect in every class that reads `id`, by `effect_of`.
    let same_everywhere =
        |id: &SemanticId, effect_of: &dyn Fn(&MuReferenceAnalysis) -> Option<SemanticId>| {
            let mut effect: Option<SemanticId> = None;
            classes.iter().all(
                |(resolved, analysis)| match (effect_of(analysis), &effect) {
                    (Some(found), Some(known)) => found == *known,
                    (Some(found), None) => {
                        effect = Some(found);
                        true
                    }
                    (None, _) => !is_read(resolved, &id.0),
                },
            )
        };
    let kept: Vec<MuReferenceAnalysis> = classes
        .iter()
        .map(|(_, analysis)| {
            let mut kept = MuReferenceAnalysis {
                referenced: Vec::new(),
                not_referenced: analysis.not_referenced.clone(),
            };
            for reference in &analysis.referenced {
                let population = &reference.population;
                if !same_everywhere(population, &|a| {
                    a.of_population(population).map(|r| r.effect.clone())
                }) {
                    kept.not_referenced.push(NotMuReferenced {
                        parameter: reference.parameter.clone(),
                        reason: NotMuReferencedReason::PopulationReadElsewhere {
                            population: population.clone(),
                        },
                    });
                    continue;
                }
                let mut reference = reference.clone();
                reference.covariate_terms.retain(|t| {
                    same_everywhere(&t.coefficient, &|a| term_effect(a, &t.coefficient))
                });
                kept.referenced.push(reference);
            }
            kept
        })
        .collect();
    Ok(kept)
}

/// The mu-references that hold within every cell of a categorical FREM model's cell table (issue
/// #494), or none without a cell table.
///
/// The compiled plan reads a shifted effect as `eta' + delta_k` ([`crate::frem_categorical`]). On
/// the identity chart that is a sum of two population parameters and an effect, whose structure
/// does not say which of the two is the mean. Before that change of variable the parameter is
/// `g(mu + eta)`, and `mu + d` with `eta' - d` gives the same value in every cell, so the analysis
/// of the model as authored is each cell's. So is a level shift's: every read of the effect is of
/// `eta' + delta_k`, whatever the read, and `delta_k + d` with `eta' - d` leaves it in place within
/// the cells the shift applies to. No expression reads a shift by name
/// (`refuse_reads_of_categorical_parameters`).
pub fn within_frem_cells(
    model: &ScientificModel,
) -> mantra_types::Result<Option<MuReferenceAnalysis>> {
    let (split, block) = model.desugar_frem()?;
    if block.is_none_or(|block| block.categories.is_none()) {
        return Ok(None);
    }
    let relations = crate::parameter_relations::resolve_parameter_relations(model)?;
    let dependents = crate::parameter_relations::relation_dependents(model);
    let (bounded, declared) = split
        .desugar_condition_sugar()?
        .desugar_bounded_variability()?;
    let lowered = bounded.desugar_random_effect_transforms()?;
    let lowered = crate::parameter_relations::lower_structural_relations(&lowered, &relations)?;
    let lowered = crate::parameter_relations::lower_effect_relations(&lowered, &relations)?;
    Ok(Some(analyze(&lowered, &declared, &dependents)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_charts_invert() {
        for chart in [
            MuChart::Identity,
            MuChart::Log,
            MuChart::ShiftedLog { lower: 2.0 },
            MuChart::Logit {
                lower: -1.0,
                upper: 3.0,
            },
            MuChart::ReflectedLog { upper: 5.0 },
        ] {
            let theta = 2.5;
            let back = chart.inverse(chart.forward(theta));
            assert!((back - theta).abs() < 1e-12, "{chart:?}: {back}");
        }
    }
}
