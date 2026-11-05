//! Parameter relations (issue #98): a declared relation between parameters that the fit honours by
//! construction, so a tied or ordered parameter is never an independent coordinate.
//!
//! A relation names a list of **dependents**, a same-length list of **sources** and a `kind`:
//!
//! - `same`: each dependent equals its source;
//! - `factor`: the dependents are collinear with the sources, one fitted scalar between them
//!   (`B_i = F * A_i`);
//! - `lt`, `le`, `gt`, `ge`: each dependent is below or above its source, strictly (`lt`, `gt`) or
//!   with equality admitted (`le`, `ge`).
//!
//! Every kind but `same` declares an **auxiliary** parameter, the one coordinate the relation adds:
//! the factor, or the gap `D` an ordering is written in (`positive` for a strict ordering,
//! `nonnegative` for a non-strict one, whose square chart reaches `D = 0`, equality, at a finite
//! coordinate). A vector of dependents shares the one auxiliary. The auxiliary is an ordinary
//! declared parameter: it is stored in the package with the dependents, the package's values must
//! satisfy the relation (a dependent incompatible with its source and auxiliary is refused by name),
//! and the fit writes every dependent from its source and auxiliary at every step.
//!
//! The map from `(A, D)` to `B` depends on the source's domain and, where more than one is
//! defensible, on a declared `form` (never defaulted):
//!
//! | domain | `factor` | `gt`/`ge` | `lt`/`le` |
//! |---|---|---|---|
//! | `positive`, `nonnegative`, `greater_than{L}`, `ratio` | `B = A F` (not `greater_than`) | `B = L + (A - L)(1 + D)` | `B = L + (A - L)/(1 + D)` |
//! | the same, `difference` | | `B = A + D` | refused |
//! | `less_than{U}`, `ratio` | refused | `B = U - (U - A)/(1 + D)` | `B = U - (U - A)(1 + D)` |
//! | `less_than{U}`, `difference` | | refused | `B = A - D` |
//! | `real` (`difference`) | `B = A F`, `F` real | `B = A + D` | `B = A - D` |
//! | `bounded{L, U}` (`ratio`, of the odds) | refused | `odds(B) = odds(A)(1 + D)` | `odds(B) = odds(A)/(1 + D)` |
//!
//! A strict `ratio` ordering on a `nonnegative` domain is refused: at `A = 0` it gives `B = A`.
//!
//! A theta relation is lowered at compile time: every `fixed` read of a dependent is rewritten into
//! the expression of its root sources and auxiliaries, and the dependents leave the plan's
//! coordinates, so every derivative path differentiates the relation exactly with no code of its
//! own. The plan keeps the compiled relations for reporting.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{Expression, ParameterDomain, ParameterRole, ScientificModel};

/// Relative agreement between a stored dependent and the value its relation gives, the cell
/// tolerance `same` uses for covariance replicas.
pub const RELATION_VALUE_TOLERANCE: f64 = 1e-12;

/// A declared relation between parameters (issue #98).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterRelation {
    pub id: SemanticId,
    pub kind: RelationKind,
    /// The parameters (or, with `block`, the effects) the relation determines.
    pub dependent: Vec<SemanticId>,
    /// Their sources, position for position.
    pub source: Vec<SemanticId>,
    /// The random-effect block whose effects `dependent` and `source` name. Absent for a relation
    /// between population parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<SemanticId>,
    /// The parameter the relation adds as a coordinate: required by every kind but `same`, which
    /// refuses one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<SemanticId>,
    /// How the auxiliary enters, where more than one form is defensible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<RelationForm>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    Same,
    Factor,
    Lt,
    Le,
    Gt,
    Ge,
}

impl RelationKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Factor => "factor",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }

    pub fn is_ordering(self) -> bool {
        matches!(self, Self::Lt | Self::Le | Self::Gt | Self::Ge)
    }

    /// Whether equality is admitted (`le`, `ge`).
    pub fn admits_equality(self) -> bool {
        matches!(self, Self::Le | Self::Ge)
    }

    /// Whether the dependent lies above its source (`gt`, `ge`).
    pub fn is_upward(self) -> bool {
        matches!(self, Self::Gt | Self::Ge)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelationForm {
    /// The gap multiplies the distance from the domain's bound (an odds ratio on `bounded`).
    Ratio,
    /// The gap adds to (or subtracts from) the source.
    Difference,
    /// An effect factor multiplies the source's covariance.
    Variance,
    /// An effect factor multiplies the source's standard deviation.
    Sd,
}

impl RelationForm {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ratio => "ratio",
            Self::Difference => "difference",
            Self::Variance => "variance",
            Self::Sd => "sd",
        }
    }
}

/// What a relation's members are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RelationTarget {
    /// Structural population parameters (thetas).
    Structural,
    /// Residual parameters (sigmas).
    Residual,
    /// Effects of one random-effect block (an Omega sub-block).
    Effects { block: SemanticId },
}

/// The scalar map from a source `a` and an auxiliary `x` to the dependent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RelationMap {
    /// `b = a`.
    Identity,
    /// `b = a x`.
    Scale,
    /// `b = a + sign x`.
    Shift { sign: f64 },
    /// `b = L + (a - L)(1 + x)` upward, `b = L + (a - L)/(1 + x)` downward.
    LowerRatio { lower: f64, upward: bool },
    /// `b = U - (U - a)/(1 + x)` upward, `b = U - (U - a)(1 + x)` downward.
    UpperRatio { upper: f64, upward: bool },
    /// `odds(b) = odds(a)(1 + x)` upward, `odds(a)/(1 + x)` downward, `odds(v) = (v - L)/(U - v)`.
    OddsRatio {
        lower: f64,
        upper: f64,
        upward: bool,
    },
}

impl RelationMap {
    /// The dependent's value.
    pub fn value(&self, a: f64, x: f64) -> f64 {
        match *self {
            Self::Identity => a,
            Self::Scale => a * x,
            Self::Shift { sign } => a + sign * x,
            Self::LowerRatio { lower, upward } => {
                let distance = a - lower;
                if upward {
                    lower + distance * (1.0 + x)
                } else {
                    lower + distance / (1.0 + x)
                }
            }
            Self::UpperRatio { upper, upward } => {
                let distance = upper - a;
                if upward {
                    upper - distance / (1.0 + x)
                } else {
                    upper - distance * (1.0 + x)
                }
            }
            Self::OddsRatio {
                lower,
                upper,
                upward,
            } => {
                let odds = (a - lower) / (upper - a);
                let odds = if upward {
                    odds * (1.0 + x)
                } else {
                    odds / (1.0 + x)
                };
                upper - (upper - lower) / (1.0 + odds)
            }
        }
    }

    /// The partial derivatives `(db/da, db/dx)` at `(a, x)`, exact: what a report chains through
    /// to give a dependent its row of the coordinate Jacobian.
    pub fn partials(&self, a: f64, x: f64) -> (f64, f64) {
        match *self {
            Self::Identity => (1.0, 0.0),
            Self::Scale => (x, a),
            Self::Shift { sign } => (1.0, sign),
            Self::LowerRatio { lower, upward } => {
                let s = 1.0 + x;
                if upward {
                    (s, a - lower)
                } else {
                    (1.0 / s, -(a - lower) / (s * s))
                }
            }
            Self::UpperRatio { upper, upward } => {
                let s = 1.0 + x;
                if upward {
                    (1.0 / s, (upper - a) / (s * s))
                } else {
                    (s, -(upper - a))
                }
            }
            Self::OddsRatio {
                lower,
                upper,
                upward,
            } => {
                let width = upper - lower;
                let odds = (a - lower) / (upper - a);
                let d_odds = width / ((upper - a) * (upper - a));
                let s = 1.0 + x;
                let (scale, d_scale) = if upward {
                    (s, 1.0)
                } else {
                    (1.0 / s, -1.0 / (s * s))
                };
                let r = odds * scale;
                let db_dr = width / ((1.0 + r) * (1.0 + r));
                (db_dr * scale * d_odds, db_dr * odds * d_scale)
            }
        }
    }

    /// The auxiliary `x` with `value(a, x) = b`, or `None` where it is undetermined (a factor of a
    /// zero source) or does not exist.
    pub fn auxiliary(&self, a: f64, b: f64) -> Option<f64> {
        let x = match *self {
            Self::Identity => return None,
            Self::Scale => {
                if a == 0.0 {
                    return None;
                }
                b / a
            }
            Self::Shift { sign } => sign * (b - a),
            Self::LowerRatio { lower, upward } => {
                let (num, den) = if upward {
                    (b - lower, a - lower)
                } else {
                    (a - lower, b - lower)
                };
                if den == 0.0 {
                    return if num == 0.0 { Some(0.0) } else { None };
                }
                num / den - 1.0
            }
            Self::UpperRatio { upper, upward } => {
                let (num, den) = if upward {
                    (upper - a, upper - b)
                } else {
                    (upper - b, upper - a)
                };
                if den == 0.0 {
                    return None;
                }
                num / den - 1.0
            }
            Self::OddsRatio {
                lower,
                upper,
                upward,
            } => {
                let odds = |v: f64| (v - lower) / (upper - v);
                let (num, den) = if upward {
                    (odds(b), odds(a))
                } else {
                    (odds(a), odds(b))
                };
                num / den - 1.0
            }
        };
        x.is_finite().then_some(x)
    }

    /// The dependent as an expression of the source's and the auxiliary's expressions.
    pub fn expression(&self, a: Expression, x: Expression) -> Expression {
        let constant = |value: f64| Expression::Constant { value };
        let one_plus = |x: Expression| Expression::Add {
            args: vec![constant(1.0), x],
        };
        let multiply = |args: Vec<Expression>| Expression::Multiply { args };
        let divide = |numerator: Expression, denominator: Expression| Expression::Divide {
            numerator: Box::new(numerator),
            denominator: Box::new(denominator),
        };
        let subtract = |left: Expression, right: Expression| Expression::Subtract {
            left: Box::new(left),
            right: Box::new(right),
        };
        let scaled = |distance: Expression, x: Expression, upward: bool| {
            if upward {
                multiply(vec![distance, one_plus(x)])
            } else {
                divide(distance, one_plus(x))
            }
        };
        match *self {
            Self::Identity => a,
            Self::Scale => multiply(vec![a, x]),
            Self::Shift { sign } => {
                if sign > 0.0 {
                    Expression::Add { args: vec![a, x] }
                } else {
                    subtract(a, x)
                }
            }
            Self::LowerRatio { lower, upward } => {
                if lower == 0.0 {
                    scaled(a, x, upward)
                } else {
                    Expression::Add {
                        args: vec![
                            constant(lower),
                            scaled(subtract(a, constant(lower)), x, upward),
                        ],
                    }
                }
            }
            Self::UpperRatio { upper, upward } => subtract(
                constant(upper),
                scaled(subtract(constant(upper), a), x, !upward),
            ),
            Self::OddsRatio {
                lower,
                upper,
                upward,
            } => {
                let odds = divide(
                    subtract(a.clone(), constant(lower)),
                    subtract(constant(upper), a),
                );
                subtract(
                    constant(upper),
                    divide(constant(upper - lower), one_plus(scaled(odds, x, upward))),
                )
            }
        }
    }
}

/// A resolved relation, with its members' roles and the map its kind, form and domain select.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompiledParameterRelation {
    pub id: SemanticId,
    pub kind: RelationKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<RelationForm>,
    pub target: RelationTarget,
    /// `(dependent, source)`, position for position.
    pub pairs: Vec<(SemanticId, SemanticId)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<SemanticId>,
    pub map: RelationMap,
}

impl CompiledParameterRelation {
    pub fn dependents(&self) -> impl Iterator<Item = &SemanticId> {
        self.pairs.iter().map(|(dependent, _)| dependent)
    }
}

/// The parameters every relation of `model` determines.
pub fn relation_dependents(model: &ScientificModel) -> BTreeSet<SemanticId> {
    model
        .parameter_relations
        .iter()
        .filter(|relation| relation.block.is_none())
        .flat_map(|relation| relation.dependent.iter().cloned())
        .collect()
}

fn refuse(relation: &ParameterRelation, message: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!(
        "parameter relation {} ({}): {message}",
        relation.id.0,
        relation.kind.name()
    ))
}

/// The domain class a map is chosen by.
fn map_for(
    relation: &ParameterRelation,
    domain: ParameterDomain,
) -> Result<(RelationMap, Option<ParameterDomain>)> {
    let kind = relation.kind;
    let form = relation.form;
    let gap_domain = if kind.admits_equality() {
        ParameterDomain::Nonnegative
    } else {
        ParameterDomain::Positive
    };
    let need_form = |allowed: &[RelationForm]| -> Result<RelationForm> {
        match form {
            Some(form) if allowed.contains(&form) => Ok(form),
            Some(form) => Err(refuse(
                relation,
                format!(
                    "form {} is not one of {} on a {} domain",
                    form.name(),
                    allowed
                        .iter()
                        .map(|f| f.name())
                        .collect::<Vec<_>>()
                        .join(", "),
                    domain_name(domain)
                ),
            )),
            None if allowed.len() == 1 => Ok(allowed[0]),
            None => Err(refuse(
                relation,
                format!(
                    "a `form` is required on a {} domain ({}); none is assumed",
                    domain_name(domain),
                    allowed
                        .iter()
                        .map(|f| f.name())
                        .collect::<Vec<_>>()
                        .join(" or ")
                ),
            )),
        }
    };
    let no_form = || -> Result<()> {
        match form {
            None => Ok(()),
            Some(form) => Err(refuse(
                relation,
                format!("takes no form (got {})", form.name()),
            )),
        }
    };
    let upward = kind.is_upward();
    let sign = if upward { 1.0 } else { -1.0 };
    Ok(match kind {
        RelationKind::Same => {
            no_form()?;
            (RelationMap::Identity, None)
        }
        RelationKind::Factor => {
            no_form()?;
            match domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => {
                    (RelationMap::Scale, Some(ParameterDomain::Positive))
                }
                ParameterDomain::Real => (RelationMap::Scale, Some(ParameterDomain::Real)),
                other => {
                    return Err(refuse(
                        relation,
                        format!(
                            "a factor does not keep a {} domain; relate its parameters by an \
                             ordering or reparametrize",
                            domain_name(other)
                        ),
                    ))
                }
            }
        }
        _ => match domain {
            ParameterDomain::Real => {
                need_form(&[RelationForm::Difference])?;
                (RelationMap::Shift { sign }, Some(gap_domain))
            }
            ParameterDomain::Positive
            | ParameterDomain::Nonnegative
            | ParameterDomain::GreaterThan { .. } => {
                let lower = match domain {
                    ParameterDomain::GreaterThan { lower } => lower,
                    _ => 0.0,
                };
                match need_form(&[RelationForm::Ratio, RelationForm::Difference])? {
                    RelationForm::Ratio => {
                        if domain == ParameterDomain::Nonnegative && !kind.admits_equality() {
                            return Err(refuse(
                                relation,
                                "a strict ratio ordering on a nonnegative domain gives B = A at \
                                 A = 0; use the difference form, or le/ge",
                            ));
                        }
                        (RelationMap::LowerRatio { lower, upward }, Some(gap_domain))
                    }
                    _ => {
                        if !upward {
                            return Err(refuse(
                                relation,
                                "the difference form cannot keep a dependent below its source \
                                 inside a lower-bounded domain; use the ratio form",
                            ));
                        }
                        (RelationMap::Shift { sign }, Some(gap_domain))
                    }
                }
            }
            ParameterDomain::LessThan { upper } => {
                match need_form(&[RelationForm::Ratio, RelationForm::Difference])? {
                    RelationForm::Ratio => {
                        (RelationMap::UpperRatio { upper, upward }, Some(gap_domain))
                    }
                    _ => {
                        if upward {
                            return Err(refuse(
                                relation,
                                "the difference form cannot keep a dependent above its source \
                                 inside an upper-bounded domain; use the ratio form",
                            ));
                        }
                        (RelationMap::Shift { sign }, Some(gap_domain))
                    }
                }
            }
            ParameterDomain::Bounded { lower, upper } => {
                need_form(&[RelationForm::Ratio])?;
                (
                    RelationMap::OddsRatio {
                        lower,
                        upper,
                        upward,
                    },
                    Some(gap_domain),
                )
            }
        },
    })
}

/// A domain as the grammar spells it.
pub fn domain_name(domain: ParameterDomain) -> String {
    match domain {
        ParameterDomain::Real => "real".into(),
        ParameterDomain::Positive => "positive".into(),
        ParameterDomain::Nonnegative => "nonnegative".into(),
        ParameterDomain::Bounded { lower, upper } => format!("bounded({lower}, {upper})"),
        ParameterDomain::GreaterThan { lower } => format!("greater_than({lower})"),
        ParameterDomain::LessThan { upper } => format!("less_than({upper})"),
    }
}

/// The map of a relation between residual parameters. A residual scale is on the log chart, so a
/// factor or an ordering between two of them is a ratio (`log B = log A + log F`, or `+- log(1 +
/// D)`); a residual parameter on any other chart (a bias, a probability, a shape) is related only
/// by `same`.
fn residual_map(
    relation: &ParameterRelation,
    domain: ParameterDomain,
) -> Result<(RelationMap, Option<ParameterDomain>)> {
    if relation.kind == RelationKind::Same {
        return map_for(relation, domain);
    }
    if !matches!(
        domain,
        ParameterDomain::Positive | ParameterDomain::Nonnegative
    ) {
        return Err(refuse(
            relation,
            format!(
                "residual parameters on a {} domain are related only by `same`; a factor or an \
                 ordering relates residual scales, which are on the log chart",
                domain_name(domain)
            ),
        ));
    }
    if relation.kind.is_ordering() {
        match relation.form {
            None | Some(RelationForm::Ratio) => {}
            Some(form) => {
                return Err(refuse(
                    relation,
                    format!(
                        "residual scales are on the log chart, so an ordering between them is a \
                         ratio; form {} is refused",
                        form.name()
                    ),
                ))
            }
        }
        let mut ratio = relation.clone();
        ratio.form = Some(RelationForm::Ratio);
        return map_for(&ratio, ParameterDomain::Positive);
    }
    map_for(relation, ParameterDomain::Positive)
}

/// Whether the auxiliary's unit must be dimensionless (a factor or ratio) or the source's own.
fn auxiliary_is_dimensionless(map: &RelationMap) -> bool {
    !matches!(map, RelationMap::Shift { .. })
}

fn values_agree(stored: f64, implied: f64) -> bool {
    stored == implied
        || (stored - implied).abs() <= RELATION_VALUE_TOLERANCE * stored.abs().max(implied.abs())
}

/// Resolves every relation of `model` against its declarations, in an order where each relation
/// comes after every relation that determines one of its sources. Every rule is checked here and
/// refused by name.
pub fn resolve_parameter_relations(
    model: &ScientificModel,
) -> Result<Vec<CompiledParameterRelation>> {
    resolve(model, true)
}

fn resolve(model: &ScientificModel, with_values: bool) -> Result<Vec<CompiledParameterRelation>> {
    if model.parameter_relations.is_empty() {
        return Ok(Vec::new());
    }
    let parameters: BTreeMap<&SemanticId, &crate::PopulationParameter> =
        model.parameters.iter().map(|p| (&p.id, p)).collect();
    let definitions = ResolvedUnitDefinitions::from_optional(model.unit_definitions.as_ref())?;
    let signature = |symbol: &str| definitions.signature(symbol);
    let mut ids = BTreeSet::new();
    let mut dependent_of: BTreeMap<SemanticId, usize> = BTreeMap::new();
    let mut auxiliaries: BTreeMap<SemanticId, SemanticId> = BTreeMap::new();
    let mut resolved = Vec::with_capacity(model.parameter_relations.len());
    for (index, relation) in model.parameter_relations.iter().enumerate() {
        if !ids.insert(relation.id.clone()) {
            return Err(MantraError::Validation(format!(
                "parameter relation id {} is declared twice",
                relation.id.0
            )));
        }
        if relation.dependent.is_empty() {
            return Err(refuse(relation, "names no dependent"));
        }
        if relation.dependent.len() != relation.source.len() {
            return Err(refuse(
                relation,
                format!(
                    "{} dependents but {} sources; they pair position for position",
                    relation.dependent.len(),
                    relation.source.len()
                ),
            ));
        }
        let mut members = BTreeSet::new();
        for id in relation.dependent.iter().chain(&relation.source) {
            if !members.insert(id) {
                return Err(refuse(relation, format!("names {} more than once", id.0)));
            }
        }
        if relation.block.is_some() {
            let compiled = resolve_effect_relation(model, relation, with_values, &mut auxiliaries)?;
            for (dependent, _) in &compiled.pairs {
                if let Some(previous) = dependent_of.insert(dependent.clone(), index) {
                    return Err(refuse(
                        relation,
                        format!(
                            "{} is already the dependent of relation {}",
                            dependent.0, model.parameter_relations[previous].id.0
                        ),
                    ));
                }
            }
            resolved.push(compiled);
            continue;
        }
        let lookup = |id: &SemanticId, what: &str| {
            parameters.get(id).copied().ok_or_else(|| {
                refuse(
                    relation,
                    format!("{what} {} is not a declared parameter", id.0),
                )
            })
        };
        let first_source = lookup(&relation.source[0], "source")?;
        let role = first_source.role;
        let target = match role {
            ParameterRole::Structural => RelationTarget::Structural,
            ParameterRole::Residual => RelationTarget::Residual,
            other => {
                return Err(refuse(
                    relation,
                    format!(
                        "relates parameters of role {other:?}; only structural and residual \
                         parameters can be related"
                    ),
                ))
            }
        };
        let domain = first_source.domain;
        let (map, auxiliary_domain) = match target {
            RelationTarget::Residual => residual_map(relation, domain)?,
            _ => map_for(relation, domain)?,
        };
        let mut pairs = Vec::with_capacity(relation.dependent.len());
        for (dependent_id, source_id) in relation.dependent.iter().zip(&relation.source) {
            let dependent = lookup(dependent_id, "dependent")?;
            let source = lookup(source_id, "source")?;
            for (what, member) in [("dependent", dependent), ("source", source)] {
                if member.role != role {
                    return Err(refuse(
                        relation,
                        format!(
                            "{what} {} has role {:?}, but the relation's members have role \
                             {role:?}",
                            member.id.0, member.role
                        ),
                    ));
                }
                if member.domain != domain {
                    return Err(refuse(
                        relation,
                        format!(
                            "{what} {} has domain {}, but the relation's members share domain \
                             {}",
                            member.id.0,
                            domain_name(member.domain),
                            domain_name(domain)
                        ),
                    ));
                }
            }
            let dependent_unit = signature(&dependent.unit.symbol)?;
            let source_unit = signature(&source.unit.symbol)?;
            if !dependent_unit.agrees(&source_unit, RELATION_VALUE_TOLERANCE) {
                return Err(refuse(
                    relation,
                    format!(
                        "dependent {} is in {} but source {} is in {}; a relation's members \
                         share their unit",
                        dependent.id.0, dependent.unit.symbol, source.id.0, source.unit.symbol
                    ),
                ));
            }
            if let Some(previous) = dependent_of.insert(dependent_id.clone(), index) {
                return Err(refuse(
                    relation,
                    format!(
                        "{} is already the dependent of relation {}; a parameter is determined \
                         by at most one relation",
                        dependent_id.0, model.parameter_relations[previous].id.0
                    ),
                ));
            }
            pairs.push((dependent_id.clone(), source_id.clone()));
        }
        let auxiliary = match (auxiliary_domain, &relation.auxiliary) {
            (None, None) => None,
            (None, Some(auxiliary)) => {
                return Err(refuse(
                    relation,
                    format!("takes no auxiliary (got {})", auxiliary.0),
                ))
            }
            (Some(_), None) => {
                return Err(refuse(
                    relation,
                    "requires an `auxiliary` parameter, the coordinate it adds",
                ))
            }
            (Some(required), Some(auxiliary_id)) => {
                let auxiliary = lookup(auxiliary_id, "auxiliary")?;
                if auxiliary.role != role {
                    return Err(refuse(
                        relation,
                        format!(
                            "auxiliary {} has role {:?}; it must have its relation's role \
                             {role:?}",
                            auxiliary_id.0, auxiliary.role
                        ),
                    ));
                }
                if auxiliary.domain != required {
                    return Err(refuse(
                        relation,
                        format!(
                            "auxiliary {} has domain {}, but this relation requires {}",
                            auxiliary_id.0,
                            domain_name(auxiliary.domain),
                            domain_name(required)
                        ),
                    ));
                }
                let unit = signature(&auxiliary.unit.symbol)?;
                if auxiliary_is_dimensionless(&map) {
                    if !unit.agrees(
                        &mantra_types::units::UnitSignature::dimensionless(),
                        RELATION_VALUE_TOLERANCE,
                    ) {
                        return Err(refuse(
                            relation,
                            format!(
                                "auxiliary {} is in {}, but a factor or ratio is dimensionless \
                                 (unit 1)",
                                auxiliary_id.0, auxiliary.unit.symbol
                            ),
                        ));
                    }
                } else {
                    let source_unit = signature(&first_source.unit.symbol)?;
                    if !unit.agrees(&source_unit, RELATION_VALUE_TOLERANCE) {
                        return Err(refuse(
                            relation,
                            format!(
                                "auxiliary {} is in {}, but a difference is in its source's unit \
                                 {}",
                                auxiliary_id.0, auxiliary.unit.symbol, first_source.unit.symbol
                            ),
                        ));
                    }
                }
                if let Some(other) = auxiliaries.insert(auxiliary_id.clone(), relation.id.clone()) {
                    return Err(refuse(
                        relation,
                        format!(
                            "auxiliary {} is already the auxiliary of relation {}; to share a \
                             factor, list both pairs in one relation",
                            auxiliary_id.0, other.0
                        ),
                    ));
                }
                Some(auxiliary_id.clone())
            }
        };
        resolved.push(CompiledParameterRelation {
            id: relation.id.clone(),
            kind: relation.kind,
            form: relation.form,
            target,
            pairs,
            auxiliary,
            map,
        });
    }
    for (auxiliary, relation) in &auxiliaries {
        let named = dependent_of.contains_key(auxiliary)
            || model
                .parameter_relations
                .iter()
                .any(|r| r.source.contains(auxiliary));
        if named {
            return Err(MantraError::Validation(format!(
                "parameter relation {}: auxiliary {} is also a member of a relation; an \
                 auxiliary is a coordinate of its own relation only",
                relation.0, auxiliary.0
            )));
        }
    }
    let ordered = order_relations(resolved, &dependent_of)?;
    if with_values {
        check_values(model, &ordered)?;
    }
    Ok(ordered)
}

/// The variance multiplier `s` an effect relation's auxiliary gives, and `ds/dx`: `g(x)` is the
/// factor `x`, `1 + x` above or `1/(1 + x)` below, and `s = g` on the `variance` form, `g^2` on the
/// `sd` form.
pub fn effect_variance_scale(relation: &CompiledParameterRelation, x: f64) -> (f64, f64) {
    let g = relation.map.value(1.0, x);
    let dg = relation.map.partials(1.0, x).1;
    match relation.form {
        Some(RelationForm::Sd) => (g * g, 2.0 * g * dg),
        _ => (g, dg),
    }
}

/// The auxiliary value giving variance multiplier `s`, where one exists.
fn effect_auxiliary_of_scale(relation: &CompiledParameterRelation, s: f64) -> Option<f64> {
    let g = match relation.form {
        Some(RelationForm::Sd) => s.sqrt(),
        _ => s,
    };
    relation.map.auxiliary(1.0, g)
}

/// Resolves a relation between the effects of one random-effect block (issue #98): `Omega_BB =
/// s(x) Omega_AA`, the dependent sub-block a scaled copy of the source's with zero covariance to
/// every other effect, where `s` is a factor or, for an ordering, `1 + D` or `1/(1 + D)` (a
/// proportional Loewner order), on the declared `variance` or `sd` form.
fn resolve_effect_relation(
    model: &ScientificModel,
    relation: &ParameterRelation,
    with_values: bool,
    auxiliaries: &mut BTreeMap<SemanticId, SemanticId>,
) -> Result<CompiledParameterRelation> {
    let block_id = relation.block.as_ref().expect("an effect relation");
    if relation.kind == RelationKind::Same {
        return Err(refuse(
            relation,
            format!(
                "an effect `same` is declared on its block: block {}'s `same` list",
                block_id.0
            ),
        ));
    }
    let block = model
        .random_effects
        .iter()
        .find(|block| block.id == *block_id)
        .ok_or_else(|| {
            refuse(
                relation,
                format!("names no random-effect block {}", block_id.0),
            )
        })?;
    if !block.level.is_subject() {
        return Err(MantraError::Unsupported(format!(
            "parameter relation {}: block {} is not subject-level; a relation between effects \
             covers the subject-level block, as `same` does",
            relation.id.0, block_id.0
        )));
    }
    let position = |id: &SemanticId, what: &str| {
        block.effects.iter().position(|e| e == id).ok_or_else(|| {
            refuse(
                relation,
                format!("{what} {} is not an effect of block {}", id.0, block_id.0),
            )
        })
    };
    let dependents: Vec<usize> = relation
        .dependent
        .iter()
        .map(|id| position(id, "dependent"))
        .collect::<Result<_>>()?;
    let sources: Vec<usize> = relation
        .source
        .iter()
        .map(|id| position(id, "source"))
        .collect::<Result<_>>()?;
    for group in &block.same {
        for id in group.source.iter().chain(group.replicas.iter().flatten()) {
            if relation.dependent.contains(id) || relation.source.contains(id) {
                return Err(refuse(
                    relation,
                    format!(
                        "effect {} is in a `same` group of block {}; an effect is tied once",
                        id.0, block_id.0
                    ),
                ));
            }
        }
    }
    let form =
        match relation.form {
            Some(form @ (RelationForm::Variance | RelationForm::Sd)) => form,
            Some(other) => {
                return Err(refuse(
                    relation,
                    format!(
                    "a relation between effects scales a covariance: its form is `variance` or \
                     `sd`, not {}",
                    other.name()
                ),
                ))
            }
            None => return Err(refuse(
                relation,
                "a relation between effects declares whether its auxiliary scales the covariance \
                 (`variance`) or the standard deviations (`sd`); none is assumed",
            )),
        };
    let (map, required) = match relation.kind {
        RelationKind::Factor => (RelationMap::Scale, ParameterDomain::Positive),
        kind => (
            RelationMap::LowerRatio {
                lower: 0.0,
                upward: kind.is_upward(),
            },
            if kind.admits_equality() {
                ParameterDomain::Nonnegative
            } else {
                ParameterDomain::Positive
            },
        ),
    };
    let auxiliary_id = relation.auxiliary.as_ref().ok_or_else(|| {
        refuse(
            relation,
            "requires an `auxiliary` parameter, the scale's coordinate",
        )
    })?;
    let auxiliary = model
        .parameters
        .iter()
        .find(|p| p.id == *auxiliary_id)
        .ok_or_else(|| {
            refuse(
                relation,
                format!("auxiliary {} is not a declared parameter", auxiliary_id.0),
            )
        })?;
    if auxiliary.role != ParameterRole::Structural {
        return Err(refuse(
            relation,
            format!(
                "auxiliary {} must be a structural parameter: it scales a covariance",
                auxiliary_id.0
            ),
        ));
    }
    if auxiliary.domain != required {
        return Err(refuse(
            relation,
            format!(
                "auxiliary {} has domain {}, but this relation requires {}",
                auxiliary_id.0,
                domain_name(auxiliary.domain),
                domain_name(required)
            ),
        ));
    }
    let definitions = ResolvedUnitDefinitions::from_optional(model.unit_definitions.as_ref())?;
    if !definitions.signature(&auxiliary.unit.symbol)?.agrees(
        &mantra_types::units::UnitSignature::dimensionless(),
        RELATION_VALUE_TOLERANCE,
    ) {
        return Err(refuse(
            relation,
            format!("auxiliary {} is a scale: its unit is 1", auxiliary_id.0),
        ));
    }
    if let Some(other) = auxiliaries.insert(auxiliary_id.clone(), relation.id.clone()) {
        return Err(refuse(
            relation,
            format!(
                "auxiliary {} is already the auxiliary of relation {}",
                auxiliary_id.0, other.0
            ),
        ));
    }
    let compiled = CompiledParameterRelation {
        id: relation.id.clone(),
        kind: relation.kind,
        form: Some(form),
        target: RelationTarget::Effects {
            block: block_id.clone(),
        },
        pairs: relation
            .dependent
            .iter()
            .cloned()
            .zip(relation.source.iter().cloned())
            .collect(),
        auxiliary: Some(auxiliary_id.clone()),
        map,
    };
    if with_values {
        let (scale, _) = effect_variance_scale(&compiled, auxiliary.value);
        let cov = &block.covariance;
        let n = block.effects.len();
        for (a, &bi) in dependents.iter().enumerate() {
            for k in 0..n {
                let within = dependents.iter().position(|&bj| bj == k);
                let expected = match within {
                    Some(b) => scale * cov[sources[a]][sources[b]],
                    None => 0.0,
                };
                if !crate::covariance_cells_agree(cov[bi][k], expected, cov[bi][bi], cov[k][k])
                    && !(expected == 0.0 && cov[bi][k] == 0.0)
                {
                    return Err(MantraError::Validation(format!(
                        "parameter relation {} ({}): block {}'s cell ({}, {}) is {}, but the \
                         relation gives {expected}: a dependent sub-block is its source's scaled by \
                         the auxiliary, with zero covariance to every other effect",
                        relation.id.0,
                        relation.kind.name(),
                        block_id.0,
                        block.effects[bi].0,
                        block.effects[k].0,
                        cov[bi][k]
                    )));
                }
            }
        }
    }
    Ok(compiled)
}

/// Writes a dependent sub-block as its source's scaled by `scale`: the covariance cells, and, where
/// the block is declared by its factor too, the dependent rows of the factor. A dependent has zero
/// covariance with every other effect, so its rows of the factor are its own columns only, where
/// they are `sqrt(scale)` times the factor of the source's principal sub-block.
fn scale_dependent_sub_block(
    block: &mut crate::RandomEffectBlock,
    pairs: &[(usize, usize)],
    scale: f64,
) -> Result<()> {
    if block.covariance.is_empty() {
        if let Some(lower) = &block.covariance_cholesky {
            block.covariance = crate::covariance_from_lower(lower);
        }
    }
    for &(bi, ai) in pairs {
        for &(bj, aj) in pairs {
            block.covariance[bi][bj] = scale * block.covariance[ai][aj];
        }
    }
    if let Some(lower) = &mut block.covariance_cholesky {
        let source: Vec<Vec<f64>> = pairs
            .iter()
            .map(|&(_, ai)| {
                pairs
                    .iter()
                    .map(|&(_, aj)| block.covariance[ai][aj])
                    .collect()
            })
            .collect();
        let factor = crate::cholesky(&source)?;
        let root = scale.sqrt();
        for (a, &(bi, _)) in pairs.iter().enumerate() {
            for value in lower[bi].iter_mut() {
                *value = 0.0;
            }
            for (b, &(bj, _)) in pairs.iter().enumerate() {
                if bj <= bi {
                    lower[bi][bj] = root * factor[a][b];
                }
            }
        }
    }
    Ok(())
}

/// The value of every effect relation's dependent cells from its source's and auxiliary's.
fn write_effect_dependents(
    model: &mut ScientificModel,
    relation: &CompiledParameterRelation,
) -> Result<()> {
    let RelationTarget::Effects { block: block_id } = &relation.target else {
        return Ok(());
    };
    let x = relation
        .auxiliary
        .as_ref()
        .map_or(0.0, |auxiliary| value_of(model, auxiliary));
    let (scale, _) = effect_variance_scale(relation, x);
    let block = model
        .random_effects
        .iter_mut()
        .find(|block| block.id == *block_id)
        .ok_or_else(|| MantraError::Validation(format!("no block {}", block_id.0)))?;
    let index = |id: &SemanticId| block.effects.iter().position(|e| e == id);
    let pairs: Vec<(usize, usize)> = relation
        .pairs
        .iter()
        .filter_map(|(d, s)| Some((index(d)?, index(s)?)))
        .collect();
    scale_dependent_sub_block(block, &pairs, scale)
}

/// Orders the relations so every relation comes after the relations determining its sources, and
/// refuses a cycle by name.
fn order_relations(
    relations: Vec<CompiledParameterRelation>,
    dependent_of: &BTreeMap<SemanticId, usize>,
) -> Result<Vec<CompiledParameterRelation>> {
    let n = relations.len();
    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);
    fn visit(
        index: usize,
        relations: &[CompiledParameterRelation],
        dependent_of: &BTreeMap<SemanticId, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<()> {
        match state[index] {
            2 => return Ok(()),
            1 => {
                return Err(MantraError::Validation(format!(
                    "parameter relation {} is part of a cycle of relations; relations form a \
                     forest",
                    relations[index].id.0
                )))
            }
            _ => {}
        }
        state[index] = 1;
        for (_, source) in &relations[index].pairs {
            if let Some(&parent) = dependent_of.get(source) {
                visit(parent, relations, dependent_of, state, order)?;
            }
        }
        state[index] = 2;
        order.push(index);
        Ok(())
    }
    for index in 0..n {
        visit(index, &relations, dependent_of, &mut state, &mut order)?;
    }
    let mut slots: Vec<Option<CompiledParameterRelation>> =
        relations.into_iter().map(Some).collect();
    Ok(order
        .into_iter()
        .map(|index| slots[index].take().expect("each relation is ordered once"))
        .collect())
}

fn value_of(model: &ScientificModel, id: &SemanticId) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id == *id)
        .map(|p| p.value)
        .expect("resolved relation member")
}

fn check_values(model: &ScientificModel, relations: &[CompiledParameterRelation]) -> Result<()> {
    for relation in relations {
        if matches!(relation.target, RelationTarget::Effects { .. }) {
            continue;
        }
        let x = relation
            .auxiliary
            .as_ref()
            .map_or(0.0, |auxiliary| value_of(model, auxiliary));
        for (dependent, source) in &relation.pairs {
            let stored = value_of(model, dependent);
            let implied = relation.map.value(value_of(model, source), x);
            if !values_agree(stored, implied) {
                return Err(MantraError::Validation(format!(
                    "parameter relation {} ({}): dependent {} is stored as {stored}, but its \
                     source and auxiliary give {implied}; a package's values must satisfy its \
                     relations (`mantra model relate` derives the auxiliary)",
                    relation.id.0,
                    relation.kind.name(),
                    dependent.0
                )));
            }
        }
    }
    Ok(())
}

/// Writes every dependent of `model` from its source and auxiliary, in relation order, after a
/// caller has moved sources or auxiliaries. A model with no relations is untouched.
pub fn write_dependents(model: &mut ScientificModel) -> Result<()> {
    if model.parameter_relations.is_empty() {
        return Ok(());
    }
    let relations = resolve_without_values(model)?;
    for relation in &relations {
        if matches!(relation.target, RelationTarget::Effects { .. }) {
            write_effect_dependents(model, relation)?;
            continue;
        }
        let x = relation
            .auxiliary
            .as_ref()
            .map_or(0.0, |auxiliary| value_of(model, auxiliary));
        for (dependent, source) in &relation.pairs {
            let value = relation.map.value(value_of(model, source), x);
            if let Some(parameter) = model.parameters.iter_mut().find(|p| p.id == *dependent) {
                parameter.value = value;
            }
        }
    }
    Ok(())
}

/// [`resolve_parameter_relations`] without the stored-value check, for a writer about to make the
/// values consistent.
fn resolve_without_values(model: &ScientificModel) -> Result<Vec<CompiledParameterRelation>> {
    resolve(model, false)
}

/// The auxiliary value that makes a relation hold for the stored dependents and sources, for an
/// authoring tool deriving it: the first pair decides it, and every other pair must agree.
pub fn derive_auxiliary(
    model: &ScientificModel,
    relation: &CompiledParameterRelation,
) -> Result<Option<f64>> {
    if relation.auxiliary.is_none() {
        return Ok(None);
    }
    let (dependent, source) = &relation.pairs[0];
    let a = value_of(model, source);
    let b = value_of(model, dependent);
    let x = relation.map.auxiliary(a, b).ok_or_else(|| {
        MantraError::Validation(format!(
            "parameter relation {} ({}): no auxiliary gives dependent {} = {b} from source {} = \
             {a}",
            relation.id.0,
            relation.kind.name(),
            dependent.0,
            source.0
        ))
    })?;
    let auxiliary = relation.auxiliary.as_ref().expect("checked above");
    let domain = model
        .parameters
        .iter()
        .find(|p| p.id == *auxiliary)
        .map(|p| p.domain)
        .expect("resolved auxiliary");
    if domain.validate_value(x).is_err() {
        return Err(MantraError::Validation(format!(
            "parameter relation {} ({}): dependent {} = {b} and source {} = {a} need auxiliary \
             {} = {x}, outside its {} domain; the values do not satisfy the relation",
            relation.id.0,
            relation.kind.name(),
            dependent.0,
            source.0,
            auxiliary.0,
            domain_name(domain)
        )));
    }
    for (dependent, source) in &relation.pairs[1..] {
        let implied = relation.map.value(value_of(model, source), x);
        let stored = value_of(model, dependent);
        if !values_agree(stored, implied) {
            return Err(MantraError::Validation(format!(
                "parameter relation {} ({}): the pairs share one auxiliary, and {x} (from {}) \
                 gives dependent {} = {implied}, not its stored {stored}",
                relation.id.0,
                relation.kind.name(),
                relation.pairs[0].0 .0,
                dependent.0
            )));
        }
    }
    Ok(Some(x))
}

/// The auxiliary `relation` needs on `model`, for an authoring tool declaring it: its domain, unit
/// symbol (`1` for a factor or ratio, the source's unit for a difference) and role. `None` for
/// `same`, which takes none. Refuses what [`resolve_parameter_relations`] would.
pub fn auxiliary_requirement(
    model: &ScientificModel,
    relation: &ParameterRelation,
) -> Result<Option<(ParameterDomain, String, ParameterRole)>> {
    let first = relation
        .source
        .first()
        .ok_or_else(|| refuse(relation, "names no source"))?;
    if relation.block.is_some() {
        let domain = match relation.kind {
            RelationKind::Same => return Ok(None),
            RelationKind::Le | RelationKind::Ge => ParameterDomain::Nonnegative,
            _ => ParameterDomain::Positive,
        };
        return Ok(Some((domain, "1".into(), ParameterRole::Structural)));
    }
    let source = model
        .parameters
        .iter()
        .find(|p| p.id == *first)
        .ok_or_else(|| {
            refuse(
                relation,
                format!("source {} is not a declared parameter", first.0),
            )
        })?;
    let (map, domain) = if source.role == ParameterRole::Residual {
        residual_map(relation, source.domain)?
    } else {
        map_for(relation, source.domain)?
    };
    Ok(domain.map(|domain| {
        let unit = if auxiliary_is_dimensionless(&map) {
            "1".to_string()
        } else {
            source.unit.symbol.clone()
        };
        (domain, unit, source.role)
    }))
}

/// Completes a package whose values a transfer has just written (issue #98): in relation order, an
/// auxiliary the transfer did not supply is derived from the supplied dependents and their sources,
/// and a dependent it did not supply is written from its source and auxiliary. A supplied dependent
/// its relation cannot give, or dependents no one auxiliary gives (an ordering the source violates),
/// is refused by name, never projected. Returns every value written, by id.
pub fn complete_after_transfer(
    model: &mut ScientificModel,
    supplied: &BTreeSet<SemanticId>,
) -> Result<BTreeMap<SemanticId, f64>> {
    let mut written = BTreeMap::new();
    if model.parameter_relations.is_empty() {
        return Ok(written);
    }
    let relations = resolve_without_values(model)?;
    for relation in &relations {
        if let RelationTarget::Effects { block: block_id } = &relation.target {
            complete_effect_relation(model, relation, block_id, supplied, &mut written)?;
            continue;
        }
        let dependents_supplied = relation
            .pairs
            .iter()
            .any(|(dependent, _)| supplied.contains(dependent));
        if let Some(auxiliary) = &relation.auxiliary {
            if dependents_supplied && !supplied.contains(auxiliary) {
                let x = derive_auxiliary(model, relation)?.expect("a relation with an auxiliary");
                set_value(model, auxiliary, x);
                written.insert(auxiliary.clone(), x);
            }
        }
        let x = relation
            .auxiliary
            .as_ref()
            .map_or(0.0, |auxiliary| value_of(model, auxiliary));
        for (dependent, source) in &relation.pairs {
            let implied = relation.map.value(value_of(model, source), x);
            if supplied.contains(dependent) {
                let stored = value_of(model, dependent);
                if !values_agree(stored, implied) {
                    return Err(MantraError::Validation(format!(
                        "parameter relation {} ({}): the transferred {} = {stored} is not what \
                         its transferred source {} and auxiliary give ({implied})",
                        relation.id.0,
                        relation.kind.name(),
                        dependent.0,
                        source.0
                    )));
                }
            } else {
                set_value(model, dependent, implied);
                written.insert(dependent.clone(), implied);
            }
        }
    }
    Ok(written)
}

/// [`complete_after_transfer`] for a relation between effects: an auxiliary not supplied is the
/// ratio of the first dependent variance to its source's, and the dependent cells are then the
/// source's scaled, refused where supplied cells disagree.
fn complete_effect_relation(
    model: &mut ScientificModel,
    relation: &CompiledParameterRelation,
    block_id: &SemanticId,
    supplied: &BTreeSet<SemanticId>,
    written: &mut BTreeMap<SemanticId, f64>,
) -> Result<()> {
    let auxiliary = relation
        .auxiliary
        .clone()
        .expect("an effect relation's auxiliary");
    if !supplied.contains(&auxiliary) {
        let block = model
            .random_effects
            .iter()
            .find(|block| block.id == *block_id)
            .expect("resolved block");
        let index = |id: &SemanticId| block.effects.iter().position(|e| e == id).expect("effect");
        let (dependent, source) = &relation.pairs[0];
        let ratio = block.covariance[index(dependent)][index(dependent)]
            / block.covariance[index(source)][index(source)];
        let x = effect_auxiliary_of_scale(relation, ratio).ok_or_else(|| {
            MantraError::Validation(format!(
                "parameter relation {} ({}): variance ratio {ratio} of {} to {} has no auxiliary",
                relation.id.0,
                relation.kind.name(),
                dependent.0,
                source.0
            ))
        })?;
        let domain = model
            .parameters
            .iter()
            .find(|p| p.id == auxiliary)
            .map(|p| p.domain)
            .expect("resolved auxiliary");
        if domain.validate_value(x).is_err() {
            return Err(MantraError::Validation(format!(
                "parameter relation {} ({}): the variance of {} over {}'s needs auxiliary {} = {x}, \
                 outside its {} domain; the covariance does not satisfy the relation",
                relation.id.0,
                relation.kind.name(),
                dependent.0,
                source.0,
                auxiliary.0,
                domain_name(domain)
            )));
        }
        set_value(model, &auxiliary, x);
        written.insert(auxiliary.clone(), x);
    }
    let before = model.clone();
    write_effect_dependents(model, relation)?;
    // A supplied dependent cell the relation does not give is refused, never projected.
    let block_before = before.random_effects.iter().find(|b| b.id == *block_id);
    let block_after = model.random_effects.iter().find(|b| b.id == *block_id);
    if let (Some(a), Some(b)) = (block_before, block_after) {
        for (i, row) in a.covariance.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let name = SemanticId(format!("omega({},{})", a.effects[i].0, a.effects[j].0));
                let mirror = SemanticId(format!("omega({},{})", a.effects[j].0, a.effects[i].0));
                let was_supplied = supplied.contains(&name) || supplied.contains(&mirror);
                if was_supplied
                    && !crate::covariance_cells_agree(
                        *value,
                        b.covariance[i][j],
                        row[i],
                        b.covariance[j][j],
                    )
                {
                    return Err(MantraError::Validation(format!(
                        "parameter relation {} ({}): the transferred covariance of {} and {} is \
                         {value}, but the relation gives {}",
                        relation.id.0,
                        relation.kind.name(),
                        a.effects[i].0,
                        a.effects[j].0,
                        b.covariance[i][j]
                    )));
                }
            }
        }
    }
    Ok(())
}

fn set_value(model: &mut ScientificModel, id: &SemanticId, value: f64) {
    if let Some(parameter) = model.parameters.iter_mut().find(|p| p.id == *id) {
        parameter.value = value;
    }
}

/// How a relation between residual parameters reaches the plan's residual coordinates (issue #98).
///
/// A residual relation is not lowered: each endpoint keeps reading its own residual slot, and a
/// dependent's slot keeps its place in `residual_parameter_ids()` but owns no coordinate (it is
/// left out of the free residual coordinates as a held one is). Its value is its relation's, and on
/// its own chart its coordinate is a sum of functions of one coordinate each,
/// `l_B = c_A + lambda(c_D)` (`lambda = log F` for a factor, `+- log(1 + D)` for an ordering, none
/// for `same`; a chain flattens to its root source). A derivative an engine site computed with
/// respect to the slot's own coordinate is folded onto those coordinates through `J`, the map from
/// coordinates to slots: a gradient becomes `J^T g`, a Hessian `J^T H J` plus each term's
/// curvature `lambda'' g_B` on the diagonal, a metric `J^T I J`, a direction `J v`. Every
/// dependent's own row and column is zero afterwards, so folding twice changes nothing, and a plan
/// with no residual relation has an empty fold that changes nothing at all.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResidualFold {
    /// Per dependent, in relation order: its residual slot and its terms `(slot, lambda',
    /// lambda'')`, each a non-dependent slot.
    pub entries: Vec<(usize, Vec<FoldTerm>)>,
}

/// One term of a dependent residual slot's coordinate: `(slot, lambda', lambda'')`.
pub type FoldTerm = (usize, f64, f64);

impl ResidualFold {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether residual slot `slot` is a dependent's.
    pub fn is_dependent(&self, slot: usize) -> bool {
        self.entries.iter().any(|(s, _)| *s == slot)
    }

    /// Per dependent, its slot and the full-width row of `J` (`offset` + slot indexing).
    fn rows(&self, n: usize, offset: usize) -> Vec<(usize, Vec<f64>)> {
        self.entries
            .iter()
            .map(|(slot, terms)| {
                let mut row = vec![0.0; n];
                for &(k, d1, _) in terms {
                    row[offset + k] += d1;
                }
                (offset + slot, row)
            })
            .collect()
    }

    /// `g <- J^T g`, the dependents' entries zeroed.
    pub fn fold_gradient(&self, gradient: &mut [f64], offset: usize) {
        if self.is_empty() {
            return;
        }
        let n = gradient.len();
        for (dependent, row) in self.rows(n, offset) {
            let g = gradient[dependent];
            gradient[dependent] = 0.0;
            for (i, w) in row.iter().enumerate() {
                if *w != 0.0 {
                    gradient[i] += w * g;
                }
            }
        }
    }

    /// `(g, H) <- (J^T g, J^T H J + sum_B lambda''_B g_B)`, both at the same point; the
    /// dependents' rows and columns zeroed.
    pub fn fold_gradient_hessian(
        &self,
        gradient: &mut [f64],
        hessian: &mut [Vec<f64>],
        offset: usize,
    ) {
        if self.is_empty() {
            return;
        }
        for (slot, terms) in &self.entries {
            let g = gradient[offset + slot];
            for &(k, _, d2) in terms {
                hessian[offset + k][offset + k] += d2 * g;
            }
        }
        self.fold_metric(hessian, offset);
        self.fold_gradient(gradient, offset);
    }

    /// `M <- J^T M J`, the dependents' rows and columns zeroed: the fold of an expected
    /// information or any other matrix with no curvature term.
    pub fn fold_metric(&self, matrix: &mut [Vec<f64>], offset: usize) {
        if self.is_empty() {
            return;
        }
        let n = matrix.len();
        let rows = self.rows(n, offset);
        // Columns: M J.
        for line in matrix.iter_mut() {
            for (dependent, row) in &rows {
                let value = line[*dependent];
                line[*dependent] = 0.0;
                for (j, w) in row.iter().enumerate() {
                    if *w != 0.0 {
                        line[j] += w * value;
                    }
                }
            }
        }
        // Rows: J^T (M J).
        for (dependent, row) in &rows {
            let line = std::mem::replace(&mut matrix[*dependent], vec![0.0; n]);
            for (i, w) in row.iter().enumerate() {
                if *w != 0.0 {
                    for (j, value) in line.iter().enumerate() {
                        matrix[i][j] += w * value;
                    }
                }
            }
        }
    }

    /// `v <- J v`: a direction over the coordinates written over the slots, each dependent's
    /// entry the first-order change of its slot coordinate.
    pub fn forward_direction(&self, direction: &mut [f64], offset: usize) {
        if self.is_empty() {
            return;
        }
        for (slot, terms) in &self.entries {
            direction[offset + slot] = terms
                .iter()
                .map(|&(k, d1, _)| d1 * direction[offset + k])
                .sum();
        }
    }
}

impl RelationMap {
    /// [`RelationMap::value`] on dual numbers: a relation's dependent as its source's and
    /// auxiliary's function, through every order the dual carries.
    pub fn dual<T: crate::DualNumber>(&self, a: &T, x: &T) -> T {
        let dimension = a.dimension();
        let one = T::constant(1.0, dimension);
        let constant = |value: f64| T::constant(value, dimension);
        let scaled = |distance: &T, upward: bool| {
            let s = one.add(x);
            if upward {
                distance.multiply(&s)
            } else {
                distance.divide(&s)
            }
        };
        match *self {
            Self::Identity => a.clone(),
            Self::Scale => a.multiply(x),
            Self::Shift { sign } => {
                if sign > 0.0 {
                    a.add(x)
                } else {
                    a.subtract(x)
                }
            }
            Self::LowerRatio { lower, upward } => {
                if lower == 0.0 {
                    scaled(a, upward)
                } else {
                    constant(lower).add(&scaled(&a.subtract(&constant(lower)), upward))
                }
            }
            Self::UpperRatio { upper, upward } => {
                constant(upper).subtract(&scaled(&constant(upper).subtract(a), !upward))
            }
            Self::OddsRatio {
                lower,
                upper,
                upward,
            } => {
                let odds = a
                    .subtract(&constant(lower))
                    .divide(&constant(upper).subtract(a));
                let r = scaled(&odds, upward);
                constant(upper).subtract(&constant(upper - lower).divide(&one.add(&r)))
            }
        }
    }
}

impl crate::ExecutableModelPlan {
    /// Whether `id` is the auxiliary of a relation between residual parameters (issue #98): a
    /// residual coordinate no endpoint reads, on its own domain's chart.
    pub fn is_residual_relation_auxiliary(&self, id: &SemanticId) -> bool {
        self.parameter_relations.iter().any(|relation| {
            relation.target == RelationTarget::Residual && relation.auxiliary.as_ref() == Some(id)
        })
    }

    /// The relations between residual parameters' auxiliaries, in relation order: the residual
    /// coordinates after every endpoint's own.
    pub fn residual_relation_auxiliaries(&self) -> Vec<SemanticId> {
        self.parameter_relations
            .iter()
            .filter(|relation| relation.target == RelationTarget::Residual)
            .filter_map(|relation| relation.auxiliary.clone())
            .collect()
    }

    /// Whether `id` is the dependent of a relation between residual parameters.
    pub fn is_residual_relation_dependent(&self, id: &SemanticId) -> bool {
        self.parameter_relations.iter().any(|relation| {
            relation.target == RelationTarget::Residual
                && relation.dependents().any(|dependent| dependent == id)
        })
    }

    /// The fold of the residual relations at the plan's current values ([`ResidualFold`]).
    pub fn residual_fold(&self) -> ResidualFold {
        let relations: Vec<&CompiledParameterRelation> = self
            .parameter_relations
            .iter()
            .filter(|relation| relation.target == RelationTarget::Residual)
            .collect();
        if relations.is_empty() {
            return ResidualFold::default();
        }
        let ids = self.residual_parameter_ids();
        let slot = |id: &SemanticId| {
            ids.iter()
                .position(|candidate| candidate == id)
                .expect("a residual relation's member is a residual coordinate")
        };
        let mut terms_of: BTreeMap<SemanticId, Vec<(usize, f64, f64)>> = BTreeMap::new();
        let mut entries = Vec::new();
        for relation in relations {
            let auxiliary_term = relation.auxiliary.as_ref().map(|auxiliary| {
                let parameter = self
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *auxiliary)
                    .expect("resolved auxiliary");
                let value = parameter.value;
                let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(value);
                // `lambda = log g(x)` with `g = x` (a factor) or `1 + x` / `1/(1 + x)` (a ratio
                // ordering): `lambda' = g'/g`, `lambda'' = g''/g - (g'/g)^2` through the chart.
                let (sign, base) = match relation.map {
                    RelationMap::Scale => (1.0, value),
                    RelationMap::LowerRatio { upward, .. } => {
                        (if upward { 1.0 } else { -1.0 }, 1.0 + value)
                    }
                    other => unreachable!("a residual relation's map is a ratio, not {other:?}"),
                };
                let first = d1 / base;
                (
                    slot(auxiliary),
                    sign * first,
                    sign * (d2 / base - first * first),
                )
            });
            for (dependent, source) in &relation.pairs {
                let mut terms = terms_of
                    .get(source)
                    .cloned()
                    .unwrap_or_else(|| vec![(slot(source), 1.0, 0.0)]);
                if let Some(term) = auxiliary_term {
                    terms.push(term);
                }
                entries.push((slot(dependent), terms.clone()));
                terms_of.insert(dependent.clone(), terms);
            }
        }
        ResidualFold { entries }
    }

    /// Per residual slot, its first derivative over the free residual coordinates: `(ordinal in
    /// free_residual_indices, d value / d coordinate)`. A free slot's is its own chart's, a held
    /// one has none, and a residual relation's dependent (issue #98) has its relation's, through
    /// the coordinates of its source and auxiliary that are free. What a first-order consumer of the
    /// residual scales (a first-order Gaussian law) reads instead of the slot's own chart.
    pub fn residual_slot_rows(&self) -> Vec<Vec<(usize, f64)>> {
        let chart = self.residual_chart_derivatives();
        let free = self.free_residual_indices();
        let ordinal = |slot: usize| free.iter().position(|&f| f == slot);
        let fold = self.residual_fold();
        (0..chart.len())
            .map(|slot| {
                if let Some((_, terms)) = fold.entries.iter().find(|(s, _)| *s == slot) {
                    terms
                        .iter()
                        .filter_map(|&(k, d1, _)| ordinal(k).map(|c| (c, chart[slot].0 * d1)))
                        .collect()
                } else {
                    ordinal(slot)
                        .map(|c| vec![(c, chart[slot].0)])
                        .unwrap_or_default()
                }
            })
            .collect()
    }

    /// Writes every residual relation's dependent dual from its source's and auxiliary's, in
    /// relation order, over duals indexed by residual slot: what a seeding site does after seeding
    /// every slot on its own chart, so a dependent carries its relation's derivatives and none of
    /// its own.
    pub fn compose_residual_relation_duals<T: crate::DualNumber>(&self, duals: &mut [T]) {
        if !self
            .parameter_relations
            .iter()
            .any(|relation| relation.target == RelationTarget::Residual)
        {
            return;
        }
        let ids = self.residual_parameter_ids();
        let slot = |id: &SemanticId| {
            ids.iter()
                .position(|candidate| candidate == id)
                .expect("a residual relation's member is a residual coordinate")
        };
        for relation in self
            .parameter_relations
            .iter()
            .filter(|relation| relation.target == RelationTarget::Residual)
        {
            let x = relation
                .auxiliary
                .as_ref()
                .map(|auxiliary| duals[slot(auxiliary)].clone());
            for (dependent, source) in &relation.pairs {
                let a = duals[slot(source)].clone();
                let x = x.clone().unwrap_or_else(|| T::constant(0.0, a.dimension()));
                duals[slot(dependent)] = relation.map.dual(&a, &x);
            }
        }
    }
}

/// Lowers every theta relation of a desugared model: each `fixed` read of a dependent becomes the
/// expression of its root sources and auxiliaries, and the dependents leave `parameters`, so they
/// are not coordinates of the plan.
pub(crate) fn lower_structural_relations(
    desugared: &ScientificModel,
    relations: &[CompiledParameterRelation],
) -> Result<ScientificModel> {
    let mut lowered = desugared.clone();
    lowered.parameter_relations.clear();
    let mut expressions: BTreeMap<SemanticId, Expression> = BTreeMap::new();
    for relation in relations {
        if relation.target != RelationTarget::Structural {
            continue;
        }
        let x = relation
            .auxiliary
            .as_ref()
            .map(|id| Expression::Fixed { id: id.clone() })
            .unwrap_or(Expression::Constant { value: 0.0 });
        for (dependent, source) in &relation.pairs {
            let a = expressions
                .get(source)
                .cloned()
                .unwrap_or_else(|| Expression::Fixed { id: source.clone() });
            expressions.insert(dependent.clone(), relation.map.expression(a, x.clone()));
        }
    }
    if expressions.is_empty() {
        return Ok(lowered);
    }
    let replacements: BTreeMap<String, serde_json::Value> = expressions
        .iter()
        .map(|(id, expression)| {
            serde_json::to_value(expression)
                .map(|value| (id.0.clone(), value))
                .map_err(|error| MantraError::Serialization(error.to_string()))
        })
        .collect::<Result<_>>()?;
    lowered
        .parameters
        .retain(|parameter| !expressions.contains_key(&parameter.id));
    let mut value = serde_json::to_value(&lowered)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    rewrite_fixed_leaves(&mut value, &replacements);
    serde_json::from_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

/// Lowers every relation between effects of a desugared model (issue #98): the dependent
/// sub-block becomes a `same` replica of its source (the latent effects share the source's
/// covariance) and every read of a dependent effect is the latent one scaled by `sqrt(s(x))`, so
/// the effect the model reads has the declared covariance `s Omega_AA`. Runs after the random-
/// effect transforms are written, so a transform applies to the scaled effect.
pub(crate) fn lower_effect_relations(
    desugared: &ScientificModel,
    relations: &[CompiledParameterRelation],
) -> Result<ScientificModel> {
    let effect_relations: Vec<&CompiledParameterRelation> = relations
        .iter()
        .filter(|r| matches!(r.target, RelationTarget::Effects { .. }))
        .collect();
    if effect_relations.is_empty() {
        return Ok(desugared.clone());
    }
    let mut lowered = desugared.clone();
    let mut scales: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for relation in effect_relations {
        let RelationTarget::Effects { block: block_id } = &relation.target else {
            unreachable!()
        };
        for (dependent, _) in &relation.pairs {
            if relation.pairs.iter().any(|(_, source)| source == dependent) {
                unreachable!("disjoint by resolution");
            }
        }
        if relations.iter().any(|other| {
            other.id != relation.id
                && other
                    .dependents()
                    .any(|d| relation.pairs.iter().any(|(_, s)| s == d))
        }) {
            return Err(MantraError::Validation(format!(
                "parameter relation {}: its source effects are another relation's dependents; a \
                 relation between effects relates a sub-block to a free one",
                relation.id.0
            )));
        }
        let block = lowered
            .random_effects
            .iter_mut()
            .find(|block| block.id == *block_id)
            .expect("resolved block");
        let index = |effects: &[SemanticId], id: &SemanticId| {
            effects
                .iter()
                .position(|e| e == id)
                .expect("resolved effect")
        };
        let pairs: Vec<(usize, usize)> = relation
            .pairs
            .iter()
            .map(|(d, s)| (index(&block.effects, d), index(&block.effects, s)))
            .collect();
        scale_dependent_sub_block(block, &pairs, 1.0)?;
        block.same.push(crate::CovarianceReplicationGroup {
            source: relation.pairs.iter().map(|(_, s)| s.clone()).collect(),
            replicas: vec![relation.pairs.iter().map(|(d, _)| d.clone()).collect()],
        });
        let x = Expression::Fixed {
            id: relation
                .auxiliary
                .clone()
                .expect("an effect relation's auxiliary"),
        };
        let g = relation
            .map
            .expression(Expression::Constant { value: 1.0 }, x);
        let factor = match relation.form {
            Some(RelationForm::Sd) => g,
            _ => Expression::Sqrt { arg: Box::new(g) },
        };
        let factor = serde_json::to_value(&factor)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        for (dependent, _) in &relation.pairs {
            scales.insert(dependent.0.clone(), factor.clone());
        }
    }
    let mut value = serde_json::to_value(&lowered)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    scale_effect_leaves(&mut value, &scales);
    serde_json::from_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

fn scale_effect_leaves(
    value: &mut serde_json::Value,
    scales: &BTreeMap<String, serde_json::Value>,
) {
    match value {
        serde_json::Value::Object(object) => {
            if object.get("op").and_then(serde_json::Value::as_str) == Some("random_effect") {
                if let Some(factor) = object
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|id| scales.get(id))
                {
                    let leaf = serde_json::Value::Object(object.clone());
                    *value = serde_json::json!({"op": "multiply", "args": [factor.clone(), leaf]});
                    return;
                }
            }
            for child in object.values_mut() {
                scale_effect_leaves(child, scales);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                scale_effect_leaves(item, scales);
            }
        }
        _ => {}
    }
}

fn rewrite_fixed_leaves(
    value: &mut serde_json::Value,
    replacements: &BTreeMap<String, serde_json::Value>,
) {
    match value {
        serde_json::Value::Object(object) => {
            if object.get("op").and_then(serde_json::Value::as_str) == Some("fixed") {
                if let Some(replacement) = object
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|id| replacements.get(id))
                {
                    *value = replacement.clone();
                    return;
                }
            }
            for child in object.values_mut() {
                rewrite_fixed_leaves(child, replacements);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                rewrite_fixed_leaves(item, replacements);
            }
        }
        _ => {}
    }
}

/// Refuses a dependent named anywhere but a `fixed` read: a declaration that names a parameter by
/// id reads it as a coordinate of its own, which a dependent is not.
pub(crate) fn check_relation_reads(
    model: &ScientificModel,
    relations: &[CompiledParameterRelation],
) -> Result<()> {
    if relations.is_empty() {
        return Ok(());
    }
    let dependents: BTreeMap<&SemanticId, &SemanticId> = relations
        .iter()
        .flat_map(|relation| relation.dependents().map(move |d| (d, &relation.id)))
        .collect();
    let refuse_named = |id: &SemanticId, place: String| -> Result<()> {
        match dependents.get(id) {
            Some(relation) => Err(MantraError::Validation(format!(
                "{} is the dependent of parameter relation {} and is named by {place}; a \
                 dependent is read only through `fixed` (name its source or auxiliary instead)",
                id.0, relation.0
            ))),
            None => Ok(()),
        }
    };
    for transform in &model.random_effect_transforms {
        for shape in transform.transform.shape_parameters() {
            refuse_named(
                shape.id,
                format!(
                    "random-effect transform {}'s shape parameter {}",
                    transform.id.0, shape.name
                ),
            )?;
        }
    }
    // An effect relation's dependent (issue #98) has a declared covariance the plan's latent block
    // does not hold: an `omega` leaf on its cells, a lumped-IOV group or a FREM block is refused.
    let mut omegas = Vec::new();
    let value_for_omega =
        serde_json::to_value(model).map_err(|e| MantraError::Serialization(e.to_string()))?;
    crate::collect_op_objects(&value_for_omega, "omega", &mut omegas);
    for leaf in omegas {
        for key in ["row", "col"] {
            if let Some(id) = leaf.get(key).and_then(serde_json::Value::as_str) {
                refuse_named(&SemanticId(id.into()), "an `omega` leaf".into())?;
            }
        }
    }
    for declaration in &model.iov_lumped {
        for eta in &declaration.group_etas {
            refuse_named(eta, format!("iov_lumped {}'s group_etas", declaration.id.0))?;
        }
    }
    if model.frem.is_some()
        && relations
            .iter()
            .any(|r| matches!(r.target, RelationTarget::Effects { .. }))
    {
        return Err(MantraError::Unsupported(
            "a FREM model's subject block is the joint block; a relation between its effects \
             (issue #98) is refused"
                .into(),
        ));
    }
    // A `sigma` leaf reads a residual scale structurally through a shadow coordinate seeded on
    // its own slot (issue #97), which a residual relation's dependent does not own.
    let value =
        serde_json::to_value(model).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let mut leaves = Vec::new();
    crate::collect_op_objects(&value, "sigma", &mut leaves);
    for leaf in leaves {
        if let Some(id) = leaf.get("id").and_then(serde_json::Value::as_str) {
            refuse_named(&SemanticId(id.into()), "a `sigma` leaf".into())?;
        }
    }
    if let Some(frem) = &model.frem {
        for trajectory in &frem.trajectories {
            for parameter in &trajectory.structural_parameters {
                refuse_named(
                    parameter,
                    format!(
                        "the FREM trajectory of {}'s structural_parameters",
                        trajectory.covariate.0
                    ),
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_model_package;
    use serde_json::{json, Value};

    const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

    fn maps() -> Vec<(RelationMap, ParameterDomain, bool)> {
        // (map, domain, upward) for each ordering map.
        vec![
            (
                RelationMap::LowerRatio {
                    lower: 0.0,
                    upward: true,
                },
                ParameterDomain::Positive,
                true,
            ),
            (
                RelationMap::LowerRatio {
                    lower: 0.0,
                    upward: false,
                },
                ParameterDomain::Positive,
                false,
            ),
            (
                RelationMap::LowerRatio {
                    lower: 2.0,
                    upward: false,
                },
                ParameterDomain::GreaterThan { lower: 2.0 },
                false,
            ),
            (
                RelationMap::UpperRatio {
                    upper: 3.0,
                    upward: true,
                },
                ParameterDomain::LessThan { upper: 3.0 },
                true,
            ),
            (
                RelationMap::UpperRatio {
                    upper: 3.0,
                    upward: false,
                },
                ParameterDomain::LessThan { upper: 3.0 },
                false,
            ),
            (
                RelationMap::OddsRatio {
                    lower: -1.0,
                    upper: 4.0,
                    upward: true,
                },
                ParameterDomain::Bounded {
                    lower: -1.0,
                    upper: 4.0,
                },
                true,
            ),
            (
                RelationMap::OddsRatio {
                    lower: -1.0,
                    upper: 4.0,
                    upward: false,
                },
                ParameterDomain::Bounded {
                    lower: -1.0,
                    upper: 4.0,
                },
                false,
            ),
            (
                RelationMap::Shift { sign: 1.0 },
                ParameterDomain::Real,
                true,
            ),
            (
                RelationMap::Shift { sign: -1.0 },
                ParameterDomain::Real,
                false,
            ),
        ]
    }

    #[test]
    fn every_ordering_map_keeps_its_side_and_domain_and_inverts() {
        for (map, domain, upward) in maps() {
            for a in [2.5, 2.9] {
                if domain.validate_value(a).is_err() {
                    continue;
                }
                // Equality exactly at a zero gap.
                assert_eq!(map.value(a, 0.0), a, "{map:?}");
                for x in [1e-6, 0.3, 4.0, 1e3] {
                    let b = map.value(a, x);
                    domain
                        .validate_value(b)
                        .unwrap_or_else(|e| panic!("{map:?} {a} {x}: {e}"));
                    assert_eq!(b > a, upward, "{map:?} a={a} x={x} b={b}");
                    assert!(b != a, "{map:?} a={a} x={x}: a positive gap is strict");
                    let (da, dx) = map.partials(a, x);
                    let h = 1e-6;
                    let fd_a = (map.value(a + h, x) - map.value(a - h, x)) / (2.0 * h);
                    let fd_x = (map.value(a, x + h) - map.value(a, x - h)) / (2.0 * h);
                    assert!((da - fd_a).abs() <= 1e-6 * da.abs().max(1.0), "{map:?} da");
                    assert!((dx - fd_x).abs() <= 1e-6 * dx.abs().max(1.0), "{map:?} dx");
                    let back = map.auxiliary(a, b).unwrap();
                    assert!((back - x).abs() <= 1e-9 * x.max(1.0), "{map:?} {x} {back}");
                }
            }
        }
    }

    fn document(parameters: &[Value], relations: Value) -> Value {
        let mut document: Value = serde_json::from_str(MODEL).unwrap();
        let model = &mut document["scientific_model"];
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .extend(parameters.iter().cloned());
        model["parameter_relations"] = relations;
        document
    }

    fn parameter(id: &str, value: f64, unit: &str, domain: Value, role: &str) -> Value {
        json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role})
    }

    fn structural(id: &str, value: f64, unit: &str, domain: Value) -> Value {
        parameter(id, value, unit, domain, "structural")
    }

    /// The refusal, whether loading (which compiles) or compiling gives it.
    fn compile_error(document: &Value) -> String {
        match load_model_package(&serde_json::to_vec(document).unwrap()) {
            Err(error) => error.to_string(),
            Ok(loaded) => loaded
                .package
                .scientific_model
                .compile()
                .unwrap_err()
                .to_string(),
        }
    }

    /// `Ka` (1.2, 1/h, positive) gt `KA_REF` by a ratio gap `D`.
    fn ka_gt(reference: f64, gap: f64, gap_domain: &str, form: Option<&str>) -> Value {
        let mut relation = json!({"id": "R", "kind": "gt", "dependent": ["Ka"],
            "source": ["KA_REF"], "auxiliary": "D"});
        if let Some(form) = form {
            relation["form"] = json!(form);
        }
        document(
            &[
                structural("KA_REF", reference, "1/h", json!("positive")),
                structural("D", gap, "1", json!(gap_domain)),
            ],
            json!([relation]),
        )
    }

    #[test]
    fn every_rule_is_refused_by_name() {
        let cases: Vec<(Value, &str)> = vec![
            (ka_gt(0.8, 0.5, "positive", None), "a `form` is required"),
            (
                ka_gt(0.8, 0.5, "nonnegative", Some("ratio")),
                "this relation requires positive",
            ),
            (
                ka_gt(0.8, 0.4, "positive", Some("ratio")),
                "is stored as 1.2",
            ),
            (
                ka_gt(0.8, 0.5, "positive", Some("variance")),
                "form variance is not one of",
            ),
            (
                document(
                    &[structural("D", 0.5, "1", json!("positive"))],
                    json!([{"id": "R", "kind": "gt", "dependent": ["Ka"], "source": ["CL"],
                            "auxiliary": "D", "form": "ratio"}]),
                ),
                "share their unit",
            ),
            (
                document(
                    &[structural("KA_REF", 1.2, "1/h", json!("positive"))],
                    json!([{"id": "R", "kind": "same", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "KA_REF"}]),
                ),
                "takes no auxiliary",
            ),
            (
                document(
                    &[structural("KA_REF", 0.8, "1/h", json!("positive"))],
                    json!([{"id": "R", "kind": "gt", "dependent": ["Ka"],
                            "source": ["KA_REF"], "form": "ratio"}]),
                ),
                "requires an `auxiliary`",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.8, "1/h", json!("positive")),
                        structural("D", 0.5, "h", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "D", "form": "ratio"}]),
                ),
                "dimensionless",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.8, "1/h", json!("positive")),
                        structural("D", 0.4, "L", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "D", "form": "difference"}]),
                ),
                "a difference is in its source's unit",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 1.8, "1/h", json!("positive")),
                        structural("D", 0.6, "1/h", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "lt", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "D", "form": "difference"}]),
                ),
                "cannot keep a dependent below its source",
            ),
            (
                document(
                    &[
                        structural(
                            "KA_REF",
                            0.8,
                            "1/h",
                            json!({"bounded": {"lower": 0.0, "upper": 5.0}}),
                        ),
                        structural("F", 1.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "factor", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "F"}]),
                ),
                "a factor does not keep a bounded(0, 5) domain",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.8, "1/h", json!("nonnegative")),
                        structural("F", 1.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "factor", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "F"}]),
                ),
                "dependent Ka has domain positive, but the relation's members share domain \
                 nonnegative",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.8, "1/h", json!("positive")),
                        structural("D", 0.5, "1", json!("positive")),
                        structural("E", 0.5, "1", json!("positive")),
                    ],
                    json!([
                        {"id": "R", "kind": "gt", "dependent": ["Ka"], "source": ["KA_REF"],
                         "auxiliary": "D", "form": "ratio"},
                        {"id": "S", "kind": "lt", "dependent": ["Ka"], "source": ["KA_REF"],
                         "auxiliary": "E", "form": "ratio"}
                    ]),
                ),
                "determined by at most one relation",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 1.2, "1/h", json!("positive")),
                        structural("KA_TOP", 1.2, "1/h", json!("positive")),
                    ],
                    json!([
                        {"id": "R", "kind": "same", "dependent": ["Ka"], "source": ["KA_REF"]},
                        {"id": "S", "kind": "same", "dependent": ["KA_REF"], "source": ["KA_TOP"]},
                        {"id": "T", "kind": "same", "dependent": ["KA_TOP"], "source": ["Ka"]}
                    ]),
                ),
                "cycle",
            ),
            (
                document(
                    &[structural("KA_REF", 1.2, "1/h", json!("positive"))],
                    json!([{"id": "R", "kind": "same", "dependent": ["Ka", "CL"],
                            "source": ["KA_REF"]}]),
                ),
                "they pair position for position",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.0, "1/h", json!("nonnegative")),
                        structural("KA_N", 0.0, "1/h", json!("nonnegative")),
                        structural("D", 0.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["KA_N"],
                            "source": ["KA_REF"], "auxiliary": "D", "form": "ratio"}]),
                ),
                "strict ratio ordering on a nonnegative domain",
            ),
            (
                document(
                    &[
                        structural("KA_REF", 0.8, "1/h", json!("positive")),
                        structural("D", 0.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["Ka"],
                            "source": ["KA_REF"], "auxiliary": "D", "form": "ratio",
                            "block": "IIV"}]),
                ),
                "dependent Ka is not an effect of block IIV",
            ),
            (
                document(
                    &[structural("F", 1.0, "1", json!("positive"))],
                    json!([{"id": "R", "kind": "factor", "dependent": ["ETA_KA"],
                            "source": ["ETA_V"], "auxiliary": "F", "block": "IIV"}]),
                ),
                "none is assumed",
            ),
            (
                // ETA_V's covariance with ETA_CL is 0.01: a dependent sub-block has none.
                document(
                    &[structural("F", 1.0, "1", json!("positive"))],
                    json!([{"id": "R", "kind": "factor", "dependent": ["ETA_V"],
                            "source": ["ETA_KA"], "auxiliary": "F", "block": "IIV",
                            "form": "variance"}]),
                ),
                "zero covariance to every other effect",
            ),
            (
                document(
                    &[structural("F", 1.0, "1", json!("positive"))],
                    json!([{"id": "R", "kind": "factor", "dependent": ["ETA_KA"],
                            "source": ["ETA_CL"], "auxiliary": "F", "block": "IIV",
                            "form": "variance"}]),
                ),
                "but the relation gives 0.09",
            ),
        ];
        let residual = |id: &str, value: f64, unit: &str, domain: Value| {
            parameter(id, value, unit, domain, "residual")
        };
        let cases = cases.into_iter().chain([
            (
                document(
                    &[
                        residual("S2", 0.06, "1", json!("nonnegative")),
                        residual("D", 0.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["S2"],
                            "source": ["SIGMA_PROP"], "auxiliary": "D", "form": "difference"}]),
                ),
                "an ordering between them is a ratio",
            ),
            (
                document(
                    &[
                        residual("B1", 0.2, "1", json!("real")),
                        residual("B2", 0.4, "1", json!("real")),
                        residual("F", 2.0, "1", json!("real")),
                    ],
                    json!([{"id": "R", "kind": "factor", "dependent": ["B2"],
                            "source": ["B1"], "auxiliary": "F"}]),
                ),
                "related only by `same`",
            ),
            (
                document(
                    &[
                        residual("S2", 0.15, "1", json!("nonnegative")),
                        structural("D", 0.5, "1", json!("positive")),
                    ],
                    json!([{"id": "R", "kind": "gt", "dependent": ["S2"],
                            "source": ["SIGMA_PROP"], "auxiliary": "D"}]),
                ),
                "it must have its relation's role",
            ),
        ]);
        for (document, expected) in cases {
            let error = compile_error(&document);
            assert!(
                error.contains(expected),
                "expected {expected:?} in: {error}"
            );
        }
    }

    #[test]
    fn a_mutator_writes_the_dependents_from_their_sources() {
        let package = load_model_package(
            &serde_json::to_vec(&ka_gt(0.8, 0.5, "positive", Some("ratio"))).unwrap(),
        )
        .unwrap()
        .package;
        let plan = package.scientific_model.compile().unwrap();
        let ids: Vec<&str> = plan
            .fixed_parameter_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect();
        assert_eq!(ids, ["CL", "V", "KA_REF", "D"]);
        let mut coordinates = plan.fixed_coordinates();
        coordinates[2] = mantra_types::math::ln(1.5);
        coordinates[3] = mantra_types::math::ln(2.0);
        let moved = plan.with_fixed_coordinates(&coordinates).unwrap();
        let ka = moved
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "Ka")
            .unwrap()
            .value;
        assert_eq!(ka, 1.5 * 3.0);
        assert_eq!(moved.parameter_relations.len(), 1);
        // The derived auxiliary inverts the relation the stored values satisfy.
        let derived = derive_auxiliary(&moved.model, &moved.parameter_relations[0]).unwrap();
        assert!((derived.unwrap() - 2.0).abs() < 1e-14);
    }

    #[test]
    fn a_dependent_named_by_a_shape_parameter_is_refused() {
        let mut document = document(
            &[
                structural("LAMBDA", 0.3, "1", json!("real")),
                structural("LAMBDA_REF", 0.3, "1", json!("real")),
            ],
            json!([{"id": "R", "kind": "same", "dependent": ["LAMBDA"], "source": ["LAMBDA_REF"]}]),
        );
        document["scientific_model"]["random_effect_transforms"] = json!([
            {"id": "T", "effect": "ETA_KA", "transform": {"kind": "box_cox", "lambda": "LAMBDA"}}
        ]);
        let error = compile_error(&document);
        assert!(error.contains("shape parameter lambda"), "{error}");
    }

    #[test]
    fn a_transfer_derives_the_auxiliary_and_refuses_a_violated_ordering() {
        use crate::estimate_transfer::{transfer_estimates, EstimateTransferRequest};
        let target = ka_gt(0.8, 0.5, "positive", Some("ratio"));
        // An untied source with Ka = 2.4 and KA_REF = 1.2 (a source fit of the same parameters
        // without the relation): D is derived, 2.4 = 1.2 (1 + 1).
        let source = |ka: f64| {
            let mut model = target["scientific_model"].clone();
            model.as_object_mut().unwrap().remove("parameter_relations");
            for parameter in model["parameters"].as_array_mut().unwrap() {
                match parameter["id"].as_str().unwrap() {
                    "Ka" => parameter["value"] = json!(ka),
                    "KA_REF" => parameter["value"] = json!(1.2),
                    _ => {}
                }
            }
            model["parameters"]
                .as_array_mut()
                .unwrap()
                .retain(|p| p["id"] != "D");
            model
        };
        let outcome = transfer_estimates(
            &source(2.4),
            target.clone(),
            &EstimateTransferRequest::default(),
        )
        .unwrap();
        assert_eq!(outcome.derived.get("D"), Some(&1.0));
        let written: Value = serde_json::from_slice(&outcome.bytes).unwrap();
        let d = written["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "D")
            .unwrap()["value"]
            .as_f64()
            .unwrap();
        assert_eq!(d, 1.0);
        // Ka below KA_REF: no positive gap gives it, and nothing is projected.
        let error =
            match transfer_estimates(&source(0.6), target, &EstimateTransferRequest::default()) {
                Err(crate::estimate_transfer::EstimateTransferError::Invalid(message)) => message,
                other => panic!("expected a refusal, got {other:?}"),
            };
        assert!(error.contains("parameter relation R (gt)"), "{error}");
    }
}
