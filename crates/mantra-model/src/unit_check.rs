//! Dimensional type-check of the model graph (issue #71).
//!
//! Units are inferred through every individual-parameter expression and compared with the
//! declared unit; built-in structural components have their parameter roles checked. The check is
//! *gradual*: a leaf whose unit the model does not declare (a covariate without a unit, a
//! generic-ODE state, a likelihood's prediction/observation) is `Free`, unifies with anything and
//! is reported in `UnitReport::unverified` rather than silently counted as verified. A definite
//! conflict between known units is always an error, including a pure scale mismatch (`mL` where
//! `L` is declared), because the numerical kernels run on raw scalars and no conversion is
//! inserted for the author.
//!
//! Every unit is read under the model's declared unit definitions (issue #240): an annotation
//! naming a declared substance (`mg{morphine}`) is part of the unit, so morphine and hydromorphone
//! masses never add, and a `conversion_factor` leaf is typed `to / from` with the declared factor
//! as its value. Every other annotation is read as UCUM reads it (as nothing) and listed in
//! `UnitReport::ignored_annotations`.
//!
//! Numeric literals adapt to their additive context (`WT - 70` is in the unit of `WT`) and are
//! dimensionless elsewhere. The one idiom accepted for a fractional power of a dimensioned value
//! is normalization by a literal, `(WT / 70) ^ 0.75`, which is reported as unverified.

use mantra_types::math;
use std::collections::{BTreeMap, BTreeSet};

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::units::{UnitDimension, UnitSignature};
use mantra_types::{MantraError, Result, SemanticId, Unit};

use crate::{
    DoseValueSource, Endpoint, Expression, GenericOdeDosing, InitialValueSource,
    ObservationLikelihood, PredictionSource, ScientificModel, StructuralComponent,
};

/// What the unit check could and could not establish.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UnitReport {
    /// Human-readable notes for every place the check could not verify a unit.
    pub unverified: Vec<String>,
    /// For each `generic_ode` derivative whose state unit is declared and whose right-hand side
    /// has a known unit, the time unit that pair implies (`state / derivative`). The model alone
    /// cannot say which time unit the events use, so the model/data boundary compares these with
    /// the event document's canonical time unit.
    pub implied_time_units: Vec<(String, UnitSignature)>,
    /// Every annotation the model's units carry that names no declared substance (issue #240),
    /// with where it was written: read as UCUM reads it, as nothing.
    pub ignored_annotations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum Ty {
    /// Unit not declared anywhere the model can see; unifies with anything.
    Free,
    /// A numeric literal: adapts to additive context, dimensionless otherwise.
    Scalar,
    Known(UnitSignature),
}

fn same_unit(a: &UnitSignature, b: &UnitSignature) -> bool {
    a.agrees(b, 1e-12)
}

/// Reads unit codes under the model's definitions and remembers what it did not interpret.
struct Reader {
    definitions: ResolvedUnitDefinitions,
    ignored: std::cell::RefCell<BTreeSet<String>>,
}

impl Reader {
    fn parse(&self, unit: &Unit, what: &str) -> Result<UnitSignature> {
        let reading = self
            .definitions
            .read(&unit.symbol)
            .map_err(|e| MantraError::Validation(format!("{what}: {e}")))?;
        let mut ignored = self.ignored.borrow_mut();
        for annotation in reading.ignored_annotations {
            ignored.insert(format!("{what}: `{{{annotation}}}` in `{}`", unit.symbol));
        }
        Ok(reading.signature)
    }
}

struct Checker<'a> {
    reader: &'a Reader,
    fixed: BTreeMap<&'a SemanticId, UnitSignature>,
    individual: BTreeMap<&'a SemanticId, UnitSignature>,
    /// The parameter currently being checked, for messages.
    subject: String,
    notes: BTreeSet<String>,
    /// Declared `generic_ode` state units by compartment id (issue #71).
    states: BTreeMap<&'a SemanticId, UnitSignature>,
    /// The units of covariates the model's interface names as input ports (issue #34).
    covariates: BTreeMap<&'a SemanticId, UnitSignature>,
    /// The declared units of the model's output ports (issue #34).
    outputs: BTreeMap<&'a SemanticId, UnitSignature>,
    /// The endpoint unit bound to the `prediction`/`observation`/`lloq`/`uloq` leaves while a
    /// likelihood expression is checked; `Free` outside a likelihood.
    endpoint_unit: Ty,
    /// Inside a likelihood, `ln` of a dimensioned argument is the density's normalization
    /// constant (`ln(2*pi*sigma^2)`): the density has units of 1/y, so its NLL is defined up to
    /// `ln` of the unit. It is accepted there and its result is a plain number.
    in_likelihood: bool,
    implied_times: Vec<(String, UnitSignature)>,
}

impl Checker<'_> {
    fn err(&self, message: impl std::fmt::Display) -> MantraError {
        MantraError::Validation(format!("unit check, {}: {message}", self.subject))
    }

    fn describe(ty: &Ty) -> String {
        match ty {
            Ty::Free => "unknown".into(),
            Ty::Scalar => "a number".into(),
            Ty::Known(s) => format!("{} (scale {:e})", s.kind_label(), s.scale()),
        }
    }

    fn dimensionless() -> Ty {
        Ty::Known(UnitSignature::dimensionless())
    }

    /// Unify operands that must agree (add, subtract, min, max, comparison, select branches).
    fn unify(&self, op: &str, tys: &[Ty]) -> Result<Ty> {
        let mut known: Option<UnitSignature> = None;
        let mut any_free = false;
        for ty in tys {
            match ty {
                Ty::Free => any_free = true,
                Ty::Scalar => {}
                Ty::Known(s) => match &known {
                    None => known = Some(s.clone()),
                    Some(k) if same_unit(k, s) => {}
                    Some(k) => {
                        let hint = if k.is_commensurable(s) {
                            " (same dimension, different scale: convert explicitly)"
                        } else {
                            ""
                        };
                        return Err(self.err(format!(
                            "{op} mixes {} and {}{hint}",
                            Self::describe(&Ty::Known(k.clone())),
                            Self::describe(&Ty::Known(s.clone()))
                        )));
                    }
                },
            }
        }
        Ok(match (known, any_free) {
            (Some(k), _) => Ty::Known(k),
            (None, true) => Ty::Free,
            (None, false) => Ty::Scalar,
        })
    }

    fn require_dimensionless(&self, op: &str, ty: Ty) -> Result<()> {
        match &ty {
            Ty::Known(s) if !s.is_dimensionless() => Err(self.err(format!(
                "{op} needs a dimensionless argument, found {}",
                Self::describe(&ty)
            ))),
            Ty::Known(s) if !same_unit(s, &UnitSignature::dimensionless()) => Err(self.err(
                format!("{op} needs a plain dimensionless argument, found a scaled unit"),
            )),
            _ => Ok(()),
        }
    }

    fn product(&self, a: Ty, b: Ty, divide: bool) -> Result<Ty> {
        // A literal is a plain number: multiplying by it never changes the unit, dividing by it
        // leaves the unit, and dividing it by a unit inverts the unit.
        Ok(match (a, b) {
            (Ty::Scalar, Ty::Scalar) => Ty::Scalar,
            (Ty::Free, _) | (_, Ty::Free) => Ty::Free,
            // A literal times a pure number (`2.0 * exp(eta)`) is still an adaptable literal
            // quantity: its unit is whatever the surrounding context declares.
            (Ty::Known(x), Ty::Scalar) | (Ty::Scalar, Ty::Known(x))
                if !divide && same_unit(&x, &UnitSignature::dimensionless()) =>
            {
                Ty::Scalar
            }
            (Ty::Known(x), Ty::Scalar) => Ty::Known(x),
            (Ty::Scalar, Ty::Known(y)) if !divide => Ty::Known(y),
            (Ty::Scalar, Ty::Known(y)) => Ty::Known(y.powi(-1).map_err(|e| self.err(e))?),
            (Ty::Known(x), Ty::Known(y)) => {
                Ty::Known(if divide { x.div(&y) } else { x.mul(&y) }.map_err(|e| self.err(e))?)
            }
        })
    }

    fn infer(&mut self, expression: &Expression) -> Result<Ty> {
        use Expression as E;
        let dimensionless = Self::dimensionless();
        Ok(match expression {
            E::Constant { .. } => Ty::Scalar,
            E::Fixed { id } => self
                .fixed
                .get(id)
                .map_or(Ty::Free, |s| Ty::Known(s.clone())),
            E::Individual { id } => self
                .individual
                .get(id)
                .map_or(Ty::Free, |s| Ty::Known(s.clone())),
            // An eta is a plain number: the exponent of `CL * exp(eta)` or an additive shift in
            // the parameter's own unit (`THETA + eta`), so it adapts like a literal.
            E::RandomEffect { .. } => Ty::Scalar,
            // Etas are plain numbers, so their covariance cells adapt like literals (issue #97).
            E::Omega(_) => Ty::Scalar,
            // Desugared to `fixed` before the check runs; never seen here.
            E::Sigma { .. } => Ty::Free,
            E::HasLag
            | E::HasSummary { .. }
            | E::HasRecordValue { .. }
            | E::HasCovariateOccurred { .. }
            | E::CategoricalCovariateEquals { .. }
            | E::MixtureClassEquals { .. } => dimensionless,
            E::State { id } => self
                .states
                .get(id)
                .map_or(Ty::Free, |s| Ty::Known(s.clone())),
            // A past value of a state is in the state's unit (issue #22); its lag's unit is
            // checked against the events' time unit at binding.
            E::Delayed(read) => self
                .states
                .get(&read.state)
                .map_or(Ty::Free, |s| Ty::Known(s.clone())),
            // The previous observed value of the same endpoint is in the endpoint's unit.
            E::Prediction | E::Observation | E::Lloq | E::Uloq | E::Lag => {
                self.endpoint_unit.clone()
            }
            E::Covariate { id } if self.covariates.contains_key(id) => {
                Ty::Known(self.covariates[id].clone())
            }
            // A clock is in its declared unit, which must be a time (issue #303); that it equals
            // the events' time unit is checked at binding.
            E::Time { unit } => {
                let signature = self.reader.parse(unit, "`time` unit")?;
                if signature.dimension() != time_dimension() {
                    return Err(self.err(format!(
                        "`time` declares unit `{}`, which is not a time",
                        unit.symbol
                    )));
                }
                Ty::Known(signature)
            }
            E::TimeSince(_)
            | E::TimeUntil(_)
            | E::NominalTime { .. }
            | E::RegimenCycleTime { .. }
            | E::Calendar { .. }
            | E::Phase { .. } => {
                let Some(leaf) = crate::clocks::ClockLeaf::of(expression) else {
                    return Err(self.err("`phase` takes a clock (issue #303)".to_owned()));
                };
                let unit = leaf.time_unit();
                let op = leaf.op();
                let signature = self.reader.parse(unit, &format!("`{op}` unit"))?;
                if signature.dimension() != time_dimension() {
                    return Err(self.err(format!(
                        "`{op}` declares unit `{}`, which is not a time",
                        unit.symbol
                    )));
                }
                // A phase is a fraction of a turn; its period and origin are in its clock's unit.
                let counted = matches!(
                    expression,
                    E::Calendar {
                        projection: crate::clocks::CalendarProjection::DayOfWeek
                            | crate::clocks::CalendarProjection::DayOfYear
                            | crate::clocks::CalendarProjection::DateOrdinal,
                        ..
                    }
                );
                if counted || matches!(expression, E::Phase { .. }) {
                    dimensionless
                } else {
                    Ty::Known(signature)
                }
            }
            E::HasTimeAnchor { .. } => dimensionless,
            // A declared conversion (issue #240): `x [from] * factor` is `x` in `to`, so the leaf
            // has the unit `to / from`, and the conversion must exist under the definitions.
            E::ConversionFactor { from, to } => {
                self.reader
                    .definitions
                    .conversion(&from.symbol, &to.symbol)
                    .map_err(|e| self.err(format!("conversion_factor: {e}")))?;
                let from = self.reader.parse(from, "conversion_factor `from`")?;
                let to = self.reader.parse(to, "conversion_factor `to`")?;
                Ty::Known(to.div(&from).map_err(|e| self.err(e))?)
            }
            // A processed value's unit is its declaration's, checked when it compiles (issue #317).
            E::Processed { .. } => Ty::Free,
            E::HasProcessed { .. } => dimensionless,
            // A step from 0 to 1 at a generated event (issue #194).
            E::ModelEventReached { .. } => dimensionless,
            // A register is a declared number of no fixed dimension, and an assessment is its
            // endpoint's prediction; both are read only by rules, which compare and assign them
            // (issue #326).
            E::Register { .. } | E::Assessed { .. } => Ty::Free,
            E::Dt | E::Summary { .. } | E::RecordValue { .. } | E::Covariate { .. } => {
                if let E::Covariate { id } = expression {
                    self.notes.insert(format!(
                        "{}: covariate `{}` has no declared unit",
                        self.subject, id.0
                    ));
                }
                // A record value's unit is the event document's declaration, which the model
                // does not hold (issue #329): unverified here, never assumed.
                if let E::RecordValue { id } = expression {
                    self.notes.insert(format!(
                        "{}: record value `{}` takes its unit from the event document",
                        self.subject, id.0
                    ));
                }
                Ty::Free
            }
            E::Add { args } => {
                let tys = args
                    .iter()
                    .map(|a| self.infer(a))
                    .collect::<Result<Vec<_>>>()?;
                self.unify("sum", &tys)?
            }
            // Matrix entries of a covariance-like matrix carry heterogeneous units (`u_i * u_j`),
            // so no single unit rule is sound for the result. Each child is still checked, and
            // the result is left unconstrained with a note rather than guessed (issue #68).
            E::LinearAlgebra(la) => {
                for child in la.children() {
                    self.infer(child)?;
                }
                self.notes.insert(format!(
                    "{}: the unit of a linear_algebra result is not inferred",
                    self.subject
                ));
                Ty::Free
            }
            // Lowered before the check runs, its units checked through the lowering's
            // declared-unit constants (issue #56).
            E::Network(call) => {
                return Err(self.err(format!(
                    "a call of network `{}` reached the unit check before it was lowered",
                    call.network.0
                )))
            }
            E::Logsumexp { args } => {
                for a in args {
                    let t = self.infer(a)?;
                    self.require_dimensionless("logsumexp", t)?;
                }
                dimensionless
            }
            E::Subtract { left, right } | E::Min { left, right } | E::Max { left, right } => {
                let (l, r) = (self.infer(left)?, self.infer(right)?);
                self.unify("difference/extremum", &[l, r])?
            }
            E::Multiply { args } => {
                let mut acc = Ty::Scalar;
                for a in args {
                    let t = self.infer(a)?;
                    acc = self.product(acc, t, false)?;
                }
                acc
            }
            E::Divide {
                numerator,
                denominator,
            } => {
                let (n, d) = (self.infer(numerator)?, self.infer(denominator)?);
                self.product(n, d, true)?
            }
            E::Pow { base, exponent } => self.infer_pow(base, exponent)?,
            E::Sqrt { arg } => match self.infer(arg)? {
                Ty::Known(s) => Ty::Known(s.sqrt().map_err(|e| self.err(e))?),
                other => other,
            },
            E::Abs { arg } | E::Negate { arg } | E::Relu { arg } => self.infer(arg)?,
            E::Select {
                lhs,
                rhs,
                then,
                otherwise,
                smoothing,
                ..
            } => {
                let (l, r) = (self.infer(lhs)?, self.infer(rhs)?);
                let compared = self.unify("select comparison", &[l, r])?;
                // A smoothing width is a length of `lhs - rhs`, in its unit exactly (issue #303).
                if let Some(smoothing) = smoothing {
                    let width = Ty::Known(
                        self.reader
                            .parse(&smoothing.unit, "select smoothing unit")?,
                    );
                    self.unify(
                        "select smoothing width against its comparison",
                        &[compared, width],
                    )?;
                }
                let (t, o) = (self.infer(then)?, self.infer(otherwise)?);
                self.unify("select branches", &[t, o])?
            }
            E::TransformedRandomEffect { transformed, .. } => self.infer(transformed)?,
            E::BoxCox { lambda, arg } => {
                for (name, e) in [("box_cox lambda", lambda), ("box_cox argument", arg)] {
                    let t = self.infer(e)?;
                    self.require_dimensionless(name, t)?;
                }
                dimensionless
            }
            E::Lbeta { left, right } => {
                for e in [left, right] {
                    let t = self.infer(e)?;
                    self.require_dimensionless("lbeta", t)?;
                }
                dimensionless
            }
            E::LgammaP { a, x }
            | E::LgammaQ { a, x }
            | E::LnLgammaP { a, x }
            | E::LnLgammaQ { a, x } => {
                for e in [a, x] {
                    let t = self.infer(e)?;
                    self.require_dimensionless("incomplete gamma", t)?;
                }
                dimensionless
            }
            E::LnSkewNormalCdf { z, alpha } => {
                for e in [z, alpha] {
                    let t = self.infer(e)?;
                    self.require_dimensionless("skew-normal cdf", t)?;
                }
                dimensionless
            }
            E::LgammaIx { x, a, b } | E::LnLgammaIx { x, a, b } => {
                for e in [x, a, b] {
                    let t = self.infer(e)?;
                    self.require_dimensionless("incomplete beta", t)?;
                }
                dimensionless
            }
            E::Exp { arg }
            | E::Log { arg }
            | E::Sin { arg }
            | E::Cos { arg }
            | E::Tan { arg }
            | E::Asin { arg }
            | E::Acos { arg }
            | E::Atan { arg }
            | E::Sinh { arg }
            | E::Cosh { arg }
            | E::Tanh { arg }
            | E::Asinh { arg }
            | E::Acosh { arg }
            | E::Atanh { arg }
            | E::Logit { arg }
            | E::Expit { arg }
            | E::Lgamma { arg }
            | E::Digamma { arg }
            | E::Trigamma { arg }
            | E::Log1p { arg }
            | E::Expm1 { arg }
            | E::Erf { arg }
            | E::LogNdtr { arg }
            | E::Softplus { arg } => {
                let t = self.infer(arg)?;
                if !(self.in_likelihood && matches!(expression, E::Log { .. })) {
                    self.require_dimensionless(transcendental_name(expression), t)?;
                }
                // The result is a plain number, so `CL = exp(LOG_CL + eta)` — a log-scale
                // parameterization whose reference unit is the declared one — is accepted and
                // reported as an assumed-unit literal, while `exp(CL)` is still rejected above.
                Ty::Scalar
            }
            // Sugar that `compile()` lowers before this pass; nothing to establish here.
            E::Condition { .. }
            | E::CategoricalSelect { .. }
            | E::CategoricalCondition { .. }
            | E::MixtureSelect { .. }
            | E::MixtureCondition { .. } => Ty::Free,
        })
    }

    fn infer_pow(&mut self, base: &Expression, exponent: &Expression) -> Result<Ty> {
        let b = self.infer(base)?;
        let e = self.infer(exponent)?;
        self.require_dimensionless("power exponent", e)?;
        let s = match &b {
            Ty::Known(s) if !s.is_dimensionless() => s.clone(),
            Ty::Known(_) | Ty::Scalar => return Ok(Self::dimensionless()),
            Ty::Free => return Ok(Ty::Free),
        };
        let Expression::Constant { value } = exponent else {
            return Err(self.err(format!(
                "a power of {} needs a literal exponent",
                Self::describe(&b)
            )));
        };
        if value.fract() == 0.0 && value.abs() <= 8.0 {
            return Ok(Ty::Known(s.powi(*value as i8).map_err(|e| self.err(e))?));
        }
        // Normalization idiom (x / literal) ^ p: the literal is taken to carry x's unit.
        if let Expression::Divide { denominator, .. } = base {
            if matches!(**denominator, Expression::Constant { .. }) {
                self.notes.insert(format!(
                    "{}: normalizing literal in a fractional power is assumed to carry the unit of its numerator",
                    self.subject
                ));
                return Ok(Self::dimensionless());
            }
        }
        // Exact rational exponents with a small denominator, e.g. 0.5 on m2.
        for q in 2..=4i8 {
            let p = value * f64::from(q);
            if (p - p.round()).abs() < 1e-12 && p.abs() <= 8.0 {
                if let Ok(root) = s.dimension().checked_root(q) {
                    let scale = math::powf(s.scale(), 1.0 / f64::from(q));
                    let rooted = UnitSignature::new(root, scale).map_err(|e| self.err(e))?;
                    return Ok(Ty::Known(
                        rooted.powi(p.round() as i8).map_err(|e| self.err(e))?,
                    ));
                }
            }
        }
        Err(self.err(format!(
            "fractional power {value} of {} is not dimensionally valid",
            Self::describe(&b)
        )))
    }

    fn require_role(
        &self,
        component: &str,
        role: &str,
        id: &SemanticId,
        expected: UnitDimension,
    ) -> Result<()> {
        let Some(sig) = self.individual.get(id).or_else(|| self.fixed.get(id)) else {
            return Ok(()); // unresolved ids are reported by the reference pass
        };
        // A role is never a substance's (`L{morphine}` cannot be written; a rate never carries one).
        if sig.dimension() != expected || !sig.substances().is_empty() {
            return Err(MantraError::Validation(format!(
                "unit check, component {component}: {role} `{}` has {} but must have {expected}",
                id.0,
                Self::describe(&Ty::Known(sig.clone()))
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "unit_check_tests.rs"]
mod tests;

fn transcendental_name(e: &Expression) -> &'static str {
    use Expression as E;
    match e {
        E::Exp { .. } => "exp",
        E::Log { .. } => "log",
        E::Sin { .. } | E::Cos { .. } | E::Tan { .. } => "trigonometric function",
        E::Asin { .. } | E::Acos { .. } | E::Atan { .. } => "inverse trigonometric function",
        E::Sinh { .. } | E::Cosh { .. } | E::Tanh { .. } => "hyperbolic function",
        E::Asinh { .. } | E::Acosh { .. } | E::Atanh { .. } => "inverse hyperbolic function",
        E::Logit { .. } => "logit",
        E::Expit { .. } => "expit",
        E::Log1p { .. } | E::Expm1 { .. } => "log1p/expm1",
        E::Softplus { .. } => "softplus",
        _ => "special function",
    }
}

#[cfg(test)]
thread_local! {
    /// Calculus tests apply arbitrary operators to a fixture's clearance and compare derivatives
    /// against finite differences; the expressions are dimensionally meaningless by design. This
    /// per-thread switch (test builds only, never reachable from a release build) lets those
    /// tests skip the check; every test of the check itself leaves it off.
    pub(crate) static SKIP_UNIT_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Check the units of a (desugared) model. Errors are definite dimensional conflicts; the report
/// lists what could not be verified.
pub(crate) fn check_model_units(model: &ScientificModel) -> Result<UnitReport> {
    #[cfg(test)]
    if SKIP_UNIT_CHECK.with(|skip| skip.get()) {
        return Ok(UnitReport::default());
    }
    let reader = Reader {
        definitions: ResolvedUnitDefinitions::from_optional(model.unit_definitions.as_ref())?,
        ignored: std::cell::RefCell::new(BTreeSet::new()),
    };
    let parse = |unit: &Unit, what: &str| reader.parse(unit, what);
    let mut fixed = BTreeMap::new();
    for p in &model.parameters {
        fixed.insert(&p.id, parse(&p.unit, &format!("parameter {}", p.id.0))?);
    }
    let mut individual = BTreeMap::new();
    for p in &model.individual_parameters {
        individual.insert(
            &p.id,
            parse(&p.unit, &format!("individual parameter {}", p.id.0))?,
        );
    }
    let mut states = BTreeMap::new();
    for component in &model.components {
        if let StructuralComponent::GenericOde {
            id,
            compartments,
            state_units,
            algebraic,
            ..
        } = component
        {
            // A variable that takes a compartment's id would type that compartment's reads by its
            // own unit, and refuse the dynamics with a unit message that names neither: refuse it
            // here by the same name the compiler gives it.
            if let Some(variable) = algebraic
                .iter()
                .find(|variable| compartments.contains(&variable.id))
            {
                return Err(MantraError::Validation(format!(
                    "generic_ode {} algebraic variable {} names a compartment or a parameter",
                    id.0, variable.id.0
                )));
            }
            for (compartment, unit) in state_units {
                states.insert(
                    compartment,
                    parse(
                        unit,
                        &format!("generic_ode {} state {}", id.0, compartment.0),
                    )?,
                );
            }
            // An algebraic variable's declared unit (issue #22) types every read of it.
            for variable in algebraic {
                if let Some(unit) = &variable.unit {
                    states.insert(
                        &variable.id,
                        parse(
                            unit,
                            &format!("generic_ode {} algebraic variable {}", id.0, variable.id.0),
                        )?,
                    );
                }
            }
        }
    }
    let mut covariates = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    if let Some(interface) = &model.interface {
        for input in &interface.inputs {
            covariates.insert(
                &input.covariate,
                parse(&input.unit, &format!("input port {}", input.id.0))?,
            );
        }
        for output in &interface.outputs {
            if let Some(unit) = &output.unit {
                outputs.insert(
                    &output.id,
                    parse(unit, &format!("output port {}", output.id.0))?,
                );
            }
        }
    }
    let mut checker = Checker {
        reader: &reader,
        fixed,
        individual,
        subject: String::new(),
        notes: BTreeSet::new(),
        states,
        covariates,
        outputs,
        endpoint_unit: Ty::Free,
        in_likelihood: false,
        implied_times: Vec::new(),
    };
    for p in &model.individual_parameters {
        checker.subject = format!("individual parameter {}", p.id.0);
        let declared = checker.individual[&p.id].clone();
        match checker.infer(&p.expression)? {
            Ty::Known(inferred) if !same_unit(&inferred, &declared) => {
                let hint = if inferred.is_commensurable(&declared) {
                    " (same dimension, different scale: convert explicitly)"
                } else {
                    ""
                };
                return Err(checker.err(format!(
                    "declared {} but the expression has {}{hint}",
                    Checker::describe(&Ty::Known(declared)),
                    Checker::describe(&Ty::Known(inferred))
                )));
            }
            Ty::Scalar if !declared.is_dimensionless() => {
                checker.notes.insert(format!(
                    "{}: a numeric literal is taken to be in the declared unit",
                    checker.subject
                ));
            }
            Ty::Free => {
                checker.notes.insert(format!(
                    "{}: declared unit not verified (expression depends on undeclared units)",
                    checker.subject
                ));
            }
            _ => {}
        }
    }
    for component in &model.components {
        check_component(&mut checker, component)?;
    }
    if let Some(interface) = &model.interface {
        for output in &interface.outputs {
            checker.subject = format!("output port {}", output.id.0);
            let Some(declared) = checker.outputs.get(&output.id).cloned() else {
                checker.infer(&output.expression)?;
                checker.notes.insert(format!(
                    "{}: declares no unit, so it is not unit-checked",
                    checker.subject
                ));
                continue;
            };
            match checker.infer(&output.expression)? {
                Ty::Known(inferred) if !same_unit(&inferred, &declared) => {
                    return Err(checker.err(format!(
                        "declared {} but the expression has {}",
                        Checker::describe(&Ty::Known(declared)),
                        Checker::describe(&Ty::Known(inferred))
                    )));
                }
                Ty::Free => {
                    checker.notes.insert(format!(
                        "{}: declared unit not verified (expression depends on undeclared units)",
                        checker.subject
                    ));
                }
                _ => {}
            }
        }
    }
    for (route, sources) in model.dose_value_blocks() {
        let label = match route {
            None => "dose_values".to_string(),
            Some(route) => format!("routes.{}.dose_values", route.label()),
        };
        check_dose_values(&mut checker, model, sources, &label)?;
    }
    for endpoint in &model.endpoints {
        check_endpoint(&mut checker, endpoint)?;
    }
    let unverified = checker.notes.into_iter().collect();
    let implied_time_units = checker.implied_times;
    Ok(UnitReport {
        unverified,
        implied_time_units,
        ignored_annotations: reader.ignored.into_inner().into_iter().collect(),
    })
}

fn dim(exps: [i8; 8]) -> UnitDimension {
    // Compose from base signatures so the layout stays owned by `mantra_types::units`.
    let bases = ["m", "s", "g", "rad", "K", "C", "cd", "mol"];
    let mut out = UnitDimension::DIMENSIONLESS;
    for (b, e) in bases.iter().zip(exps) {
        if e != 0 {
            if let Ok(sig) = mantra_types::units::engine().signature(b) {
                if let Ok(d) = sig.dimension().checked_powi(e) {
                    if let Ok(next) = out.checked_mul(d) {
                        out = next;
                    }
                }
            }
        }
    }
    out
}

fn time_dimension() -> UnitDimension {
    dim([0, 1, 0, 0, 0, 0, 0, 0])
}

/// An amount is a mass or an amount of substance — never a count, and the two are distinct.
fn is_amount(d: UnitDimension) -> bool {
    d == dim([0, 0, 1, 0, 0, 0, 0, 0]) || d == dim([0, 0, 0, 0, 0, 0, 0, 1])
}

fn is_amount_rate(d: UnitDimension) -> bool {
    d.checked_mul(time_dimension()).is_ok_and(is_amount)
}

impl Checker<'_> {
    fn lookup(&self, id: &SemanticId) -> Option<UnitSignature> {
        self.individual
            .get(id)
            .or_else(|| self.fixed.get(id))
            .cloned()
    }

    fn require_amount_rate(&self, component: &str, role: &str, id: &SemanticId) -> Result<()> {
        match self.lookup(id) {
            Some(sig) if !is_amount_rate(sig.dimension()) => Err(MantraError::Validation(format!(
                "unit check, component {component}: {role} `{}` has {} but must be an amount per time",
                id.0,
                Self::describe(&Ty::Known(sig))
            ))),
            _ => Ok(()),
        }
    }

    /// `id` must be exactly `expected` (dimension and scale) when both are known.
    fn require_unit(&self, subject: &str, role: &str, id: &SemanticId, expected: Ty) -> Result<()> {
        let (Some(sig), Ty::Known(want)) = (self.lookup(id), &expected) else {
            return Ok(());
        };
        if same_unit(&sig, want) {
            return Ok(());
        }
        let hint = if sig.is_commensurable(want) {
            " (same dimension, different scale: convert explicitly)"
        } else {
            ""
        };
        Err(MantraError::Validation(format!(
            "unit check, {subject}: {role} `{}` has {} but must have {}{hint}",
            id.0,
            Self::describe(&Ty::Known(sig)),
            Self::describe(&expected)
        )))
    }

    /// A likelihood expression's contribution is a negative log density: a plain number.
    fn require_plain_number(&self, what: &str, ty: Ty) -> Result<()> {
        self.require_dimensionless(what, ty)
    }
}

/// A stoichiometric coefficient is a number, so the states one reaction changes share one unit
/// where they declare one (issue #329); the derivative check then types each flux through `N v`.
fn check_reaction_units(
    c: &mut Checker<'_>,
    id: &SemanticId,
    reactions: &[crate::reactions::Reaction],
) -> Result<()> {
    for reaction in reactions {
        let mut first: Option<(&SemanticId, _)> = None;
        for state in reaction.stoichiometry.keys() {
            let Some(unit) = c.states.get(state).cloned() else {
                continue;
            };
            match &first {
                None => first = Some((state, unit)),
                Some((other, other_unit)) if !same_unit(other_unit, &unit) => {
                    return Err(MantraError::Validation(format!(
                        "unit check, generic_ode {}: reaction {} changes {} and {}, whose \
                         declared units differ; a stoichiometric coefficient is a number, so the \
                         states one reaction changes share one unit (issue #329)",
                        id.0, reaction.id.0, other.0, state.0
                    )));
                }
                Some(_) => {}
            }
        }
    }
    Ok(())
}

fn check_generic_ode(
    c: &mut Checker<'_>,
    id: &SemanticId,
    compartments: &[SemanticId],
    derivatives: &[Expression],
    dosing: &GenericOdeDosing,
    initial_state: &BTreeMap<SemanticId, InitialValueSource>,
) -> Result<()> {
    for (compartment, derivative) in compartments.iter().zip(derivatives) {
        c.subject = format!("generic_ode {}: d({})/dt", id.0, compartment.0);
        let ty = c.infer(derivative)?;
        let state = c.states.get(compartment).cloned();
        match (state, &ty) {
            (Some(state), Ty::Known(rhs)) => {
                let implied = state.div(rhs).map_err(|e| c.err(e))?;
                if implied.dimension() != time_dimension() || !implied.substances().is_empty() {
                    return Err(c.err(format!(
                        "the state has {} so its derivative must have that per time, found {}",
                        Checker::describe(&Ty::Known(state.clone())),
                        Checker::describe(&ty)
                    )));
                }
                // One solve has one time axis: every derivative must imply the same time unit.
                let prefix = format!("generic_ode {}:", id.0);
                if let Some((other, time)) = c
                    .implied_times
                    .iter()
                    .find(|(label, _)| label.starts_with(&prefix))
                {
                    if !same_unit(time, &implied) {
                        return Err(c.err(format!(
                            "implies a time unit of scale {:e} s, but {other} implies {:e} s; one \
                             solve has one time unit",
                            implied.scale(),
                            time.scale()
                        )));
                    }
                }
                c.implied_times.push((c.subject.clone(), implied));
            }
            (Some(_), _) => {
                c.notes.insert(format!(
                    "{}: derivative unit not verified (expression depends on undeclared units)",
                    c.subject
                ));
            }
            (None, _) => {
                c.notes.insert(format!(
                    "{}: state `{}` declares no unit (state_units), so its derivative is not verified",
                    c.subject, compartment.0
                ));
            }
        }
    }
    for (compartment, source) in initial_state {
        c.subject = format!("generic_ode {}: initial state {}", id.0, compartment.0);
        if let (InitialValueSource::Individual { id: source_id }, Some(state)) =
            (source, c.states.get(compartment).cloned())
        {
            c.require_unit(
                &c.subject.clone(),
                "initial amount",
                source_id,
                Ty::Known(state),
            )?;
        }
    }
    let subject = format!("generic_ode {}", id.0);
    if let Some((rate, bioavailability)) = dosing.transit_fields() {
        c.require_role(
            &subject,
            "transit rate",
            rate,
            dim([0, -1, 0, 0, 0, 0, 0, 0]),
        )?;
        if let Some(f) = bioavailability {
            c.require_role(&subject, "bioavailability", f, UnitDimension::DIMENSIONLESS)?;
        }
    }
    Ok(())
}

/// Model-level dose-quantity sources (issue #99): an `Individual` value must have the dimension
/// of the quantity it supplies, and an amount must agree with the dosed compartment's state unit.
fn check_dose_values(
    c: &mut Checker<'_>,
    model: &ScientificModel,
    sources: &crate::DoseValueSources,
    label: &str,
) -> Result<()> {
    let dosed = model
        .components
        .iter()
        .find_map(|component| match component {
            StructuralComponent::GenericOde { dosing, .. } => dosing
                .dosed_compartments()
                .into_iter()
                .find_map(|target| c.states.get(target).cloned()),
            _ => None,
        });
    for (slot, source) in sources.declared() {
        let DoseValueSource::Individual { id } = source else {
            continue;
        };
        let subject = format!("{label}.{slot}");
        let Some(sig) = c.lookup(id) else { continue };
        let ok = match slot {
            "amount" => is_amount(sig.dimension()),
            "rate" => is_amount_rate(sig.dimension()),
            "duration" | "lag" => sig.dimension() == time_dimension(),
            _ => sig.is_dimensionless(),
        };
        if !ok {
            return Err(MantraError::Validation(format!(
                "unit check, {subject}: `{}` has {} which is not a valid {slot}",
                id.0,
                Checker::describe(&Ty::Known(sig))
            )));
        }
        if slot == "amount" {
            if let Some(state) = &dosed {
                c.require_unit(&subject, "amount", id, Ty::Known(state.clone()))?;
            }
        }
    }
    Ok(())
}

fn check_endpoint(c: &mut Checker<'_>, endpoint: &Endpoint) -> Result<()> {
    c.subject = format!("endpoint {}", endpoint.id.0);
    let unit = endpoint
        .unit
        .as_ref()
        .map(|u| c.reader.parse(u, &c.subject))
        .transpose()?;
    if unit.is_none() {
        c.notes.insert(format!(
            "{}: declares no unit, so its likelihood is not unit-checked",
            c.subject
        ));
    }
    if let (PredictionSource::Output { id }, Some(u)) = (&endpoint.prediction, &unit) {
        if let Some(port) = c.outputs.get(id) {
            if !same_unit(port, u) {
                return Err(c.err(format!(
                    "observes output `{}` with {} but declares the unit {}",
                    id.0,
                    Checker::describe(&Ty::Known(port.clone())),
                    Checker::describe(&Ty::Known(u.clone()))
                )));
            }
        }
    }
    if let (PredictionSource::Compartment { id }, Some(u)) = (&endpoint.prediction, &unit) {
        if let Some(state) = c.states.get(id) {
            if !same_unit(state, u) {
                return Err(c.err(format!(
                    "predicts compartment `{}` with {} but declares the unit {}",
                    id.0,
                    Checker::describe(&Ty::Known(state.clone())),
                    Checker::describe(&Ty::Known(u.clone()))
                )));
            }
        }
    }
    c.endpoint_unit = unit.map_or(Ty::Free, Ty::Known);
    c.in_likelihood = true;
    let result = check_likelihood(c, &endpoint.likelihood);
    c.in_likelihood = false;
    c.endpoint_unit = Ty::Free;
    result
}

fn check_likelihood(c: &mut Checker<'_>, likelihood: &ObservationLikelihood) -> Result<()> {
    use ObservationLikelihood as L;
    let subject = c.subject.clone();
    let none = UnitDimension::DIMENSIONLESS;
    match likelihood {
        L::AdditiveNormal { sigma_add } => {
            c.require_unit(
                &subject,
                "additive residual SD",
                sigma_add,
                c.endpoint_unit.clone(),
            )?;
        }
        L::ProportionalNormal { sigma_prop } => {
            c.require_role(&subject, "proportional residual SD", sigma_prop, none)?;
        }
        L::CombinedNormal {
            sigma_add,
            sigma_prop,
        }
        | L::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => {
            c.require_unit(
                &subject,
                "additive residual SD",
                sigma_add,
                c.endpoint_unit.clone(),
            )?;
            c.require_role(&subject, "proportional residual SD", sigma_prop, none)?;
        }
        L::Custom {
            observed_nll,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            fisher_weight,
            expected_observation,
            ..
        } => {
            for (what, expression) in [
                ("observed_nll", Some(observed_nll)),
                ("censored_nll", censored_nll.as_ref()),
                ("right_censored_nll", right_censored_nll.as_deref()),
                ("interval_censored_nll", interval_censored_nll.as_deref()),
            ] {
                let Some(expression) = expression else {
                    continue;
                };
                c.subject = format!("{subject}, {what}");
                let ty = c.infer(expression)?;
                c.require_plain_number(&format!("{what} (a negative log density)"), ty)?;
            }
            if let Some(expression) = expected_observation {
                c.subject = format!("{subject}, expected_observation");
                let ty = c.infer(expression)?;
                c.unify(
                    "expected_observation against the endpoint unit",
                    &[ty, c.endpoint_unit.clone()],
                )?;
            }
            if let Some(expression) = fisher_weight {
                c.subject = format!("{subject}, fisher_weight");
                let ty = c.infer(expression)?;
                if let (Ty::Known(w), Ty::Known(u)) = (&ty, &c.endpoint_unit) {
                    let want = u.powi(-2).map_err(|e| c.err(e))?;
                    if !same_unit(w, &want) {
                        return Err(c.err(format!(
                            "the Fisher weight of the prediction must have {} but has {}",
                            Checker::describe(&Ty::Known(want)),
                            Checker::describe(&ty)
                        )));
                    }
                }
            }
            c.subject = subject;
        }
        L::GeometricDistance {
            response_scale,
            dispersion,
            ..
        } => {
            c.require_role(&subject, "distance dispersion", dispersion, none)?;
            let Ty::Known(endpoint) = c.endpoint_unit.clone() else {
                return Err(c.err(
                    "geometric_distance weighs a response against a time, so the endpoint \
declares its unit (issue #501)",
                ));
            };
            let scale = c
                .reader
                .parse(&response_scale.unit, &format!("{subject}, response scale"))?;
            if !same_unit(&scale, &endpoint) {
                return Err(c.err(format!(
                    "the response scale has {} and the endpoint {}; no conversion is inserted",
                    Checker::describe(&Ty::Known(scale)),
                    Checker::describe(&Ty::Known(endpoint))
                )));
            }
        }
        L::AggregateLikelihood { terms } => {
            for term in terms {
                let outer = c.endpoint_unit.clone();
                // A term scoring a declared summary statistic reads that statistic as its
                // `observation`; the model declares no unit for a statistic.
                if matches!(
                    term.observation,
                    crate::AggregateObservationSource::Summary { .. }
                ) {
                    c.endpoint_unit = Ty::Free;
                }
                let result = check_likelihood(c, &term.likelihood);
                c.endpoint_unit = outer;
                result?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_component(c: &mut Checker<'_>, component: &StructuralComponent) -> Result<()> {
    use StructuralComponent as S;
    let volume = dim([3, 0, 0, 0, 0, 0, 0, 0]);
    let time_inv = dim([0, -1, 0, 0, 0, 0, 0, 0]);
    let flow = dim([3, -1, 0, 0, 0, 0, 0, 0]);
    let name = |id: &SemanticId| id.0.clone();
    match component {
        S::OneCompartmentLinear {
            id,
            clearance,
            volume: v,
            ..
        } => {
            let n = name(id);
            c.require_role(&n, "clearance", clearance, flow)?;
            c.require_role(&n, "volume", v, volume)?;
            if let Some(ka) = component.one_compartment_absorption_rate() {
                c.require_role(&n, "absorption rate", ka, time_inv)?;
            }
        }
        S::MammillaryLinear {
            id,
            central_clearance,
            central_volume,
            peripherals,
            ..
        }
        | S::TransitAbsorptionLinear {
            id,
            central_clearance,
            central_volume,
            peripherals,
            ..
        } => {
            let n = name(id);
            c.require_role(&n, "central clearance", central_clearance, flow)?;
            c.require_role(&n, "central volume", central_volume, volume)?;
            for p in peripherals {
                c.require_role(&n, "peripheral clearance", &p.clearance, flow)?;
                c.require_role(&n, "peripheral volume", &p.volume, volume)?;
            }
        }
        S::OneCompartmentMichaelisMenten {
            id,
            vmax,
            km,
            volume: v,
            ..
        } => {
            let n = name(id);
            c.require_role(&n, "volume", v, volume)?;
            // The kernel is dA/dt = -Vmax*A/(Km + A): Km is an amount and Vmax an amount rate, so
            // Vmax/Km is a first-order rate whichever amount unit the model uses.
            if let (Some(vm), Some(k)) = (
                c.individual.get(vmax).or_else(|| c.fixed.get(vmax)),
                c.individual.get(km).or_else(|| c.fixed.get(km)),
            ) {
                let ratio = vm
                    .div(k)
                    .map_err(|e| MantraError::Validation(e.to_string()))?;
                if ratio.dimension() != time_inv {
                    return Err(MantraError::Validation(format!(
                        "unit check, component {n}: vmax/km has {} but must have {time_inv}",
                        ratio.dimension()
                    )));
                }
            }
        }
        S::MatrixExponential {
            id,
            transfers,
            eliminations,
            ..
        } => {
            let n = name(id);
            for t in transfers {
                c.require_role(&n, "transfer rate", &t.rate, time_inv)?;
            }
            for e in eliminations {
                c.require_role(&n, "elimination rate", &e.rate, time_inv)?;
            }
        }
        S::OneCompartmentZeroOrderElimination {
            id, k0, volume: v, ..
        } => {
            let n = name(id);
            c.require_role(&n, "volume", v, volume)?;
            // The kernel is dA/dt = -k0: an amount per time whichever amount unit the model uses.
            c.require_amount_rate(&n, "zero-order elimination rate", k0)?;
        }
        S::GenericOde {
            id,
            compartments,
            derivatives,
            dosing,
            initial_state,
            reactions,
            algebraic,
            ..
        } => {
            check_reaction_units(c, id, reactions)?;
            check_generic_ode(c, id, compartments, derivatives, dosing, initial_state)?;
            // Issue #22: a constraint is typed as any expression is, so a sum of terms in
            // different units is refused; its own unit is free (it is set to zero).
            for variable in algebraic {
                c.subject = format!("generic_ode {}: constraint of {}", id.0, variable.id.0);
                c.infer(&variable.constraint)?;
            }
        }
    }
    Ok(())
}
