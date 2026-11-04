//! Executable unit semantics: a MANTRA-owned boundary over a unit engine.
//!
//! The wire form of a unit stays its authored UCUM code (`mantra_types::Unit`).
//! This module turns a code into a [`UnitSignature`] (dimension plus a scale to the engine's
//! canonical base) and offers a small [`Quantity`] layer for dimensioned arithmetic.
//!
//! Only [`UcumEngine`] touches the third-party `ucum` crate. Dependency types never appear in
//! serialized structures, the [`UnitSignature`], or an `ExecutableModelPlan`, so the engine can
//! be replaced without a schema migration.
//!
//! ## Stricter than UCUM
//!
//! UCUM treats the mole as a dimensionless number. MANTRA does not: amount of substance is an
//! eighth dimension tracked here, so `mmol`, `mg` and `1` (a count) are never interchangeable.
//! Converting mass to moles needs a declared molar mass, which is not implied by a unit code; it
//! comes from a `mantra.unit-definitions` document (issue #240, [`crate::unit_definitions`]).
//! Under such a document an annotation that names a declared substance (`mg{morphine}`) is a
//! further base dimension of the signature, so morphine and hydromorphone masses never add; every
//! other annotation keeps UCUM's meaning and is ignored.
//! Offset and logarithmic units (`Cel`, `[degF]`, `dB`, `[pH]`) are rejected: an affine map is
//! not a scale factor and cannot be applied to a rate, a covariance or a derivative.

use std::collections::BTreeMap;
use std::fmt;

use thiserror::Error;

const NDIM: usize = 8;
/// Index of the MANTRA-owned amount-of-substance exponent (UCUM's seven come first).
const AMOUNT: usize = 7;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UnitError {
    #[error("unit `{symbol}` is not valid UCUM: {reason}")]
    Invalid { symbol: String, reason: String },
    #[error("unit `{symbol}` is not multiplicative ({kind}); offset and logarithmic units are unsupported")]
    NonMultiplicative { symbol: String, kind: &'static str },
    #[error("unit `{symbol}` has a non-finite or non-positive scale")]
    BadScale { symbol: String },
    #[error("dimension mismatch: `{left}` vs `{right}`")]
    Mismatch { left: String, right: String },
    #[error("dimension exponent overflow")]
    Overflow,
    #[error("dimension {dimension} has no exact integer {degree}th root")]
    NoRoot { dimension: String, degree: i8 },
}

/// Integer exponents over the seven UCUM base dimensions plus amount of substance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct UnitDimension([i8; NDIM]);

const NAMES: [&str; NDIM] = ["L", "T", "M", "A", "Θ", "Q", "J", "N"];

impl UnitDimension {
    pub const DIMENSIONLESS: Self = Self([0; NDIM]);

    pub fn is_dimensionless(&self) -> bool {
        self.0 == [0; NDIM]
    }

    pub fn exponents(&self) -> [i8; NDIM] {
        self.0
    }

    /// The exponent of the amount-of-substance dimension.
    pub fn amount_exponent(&self) -> i8 {
        self.0[AMOUNT]
    }

    pub fn checked_mul(self, other: Self) -> Result<Self, UnitError> {
        let mut out = [0i8; NDIM];
        for (o, (a, b)) in out.iter_mut().zip(self.0.iter().zip(other.0.iter())) {
            *o = a.checked_add(*b).ok_or(UnitError::Overflow)?;
        }
        Ok(Self(out))
    }

    pub fn inverse(self) -> Result<Self, UnitError> {
        let mut out = [0i8; NDIM];
        for (o, a) in out.iter_mut().zip(self.0.iter()) {
            *o = a.checked_neg().ok_or(UnitError::Overflow)?;
        }
        Ok(Self(out))
    }

    pub fn checked_div(self, other: Self) -> Result<Self, UnitError> {
        self.checked_mul(other.inverse()?)
    }

    pub fn checked_powi(self, n: i8) -> Result<Self, UnitError> {
        let mut out = [0i8; NDIM];
        for (o, a) in out.iter_mut().zip(self.0.iter()) {
            *o = a.checked_mul(n).ok_or(UnitError::Overflow)?;
        }
        Ok(Self(out))
    }

    /// Exact `degree`-th root; fails unless every exponent is divisible.
    pub fn checked_root(self, degree: i8) -> Result<Self, UnitError> {
        if degree <= 0 || self.0.iter().any(|e| e % degree != 0) {
            return Err(UnitError::NoRoot {
                dimension: self.to_string(),
                degree,
            });
        }
        let mut out = self.0;
        out.iter_mut().for_each(|e| *e /= degree);
        Ok(Self(out))
    }
}

impl fmt::Display for UnitDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_dimensionless() {
            return f.write_str("1");
        }
        let mut first = true;
        for (name, e) in NAMES.iter().zip(self.0.iter()) {
            if *e == 0 {
                continue;
            }
            if !first {
                f.write_str("·")?;
            }
            first = false;
            if *e == 1 {
                f.write_str(name)?;
            } else {
                write!(f, "{name}^{e}")?;
            }
        }
        Ok(())
    }
}

/// A parsed unit: its dimension and a multiplicative scale to the engine's canonical base.
///
/// The scale is only meaningful as a ratio between two signatures of the same dimension; see
/// [`UnitSignature::factor_to`].
#[derive(Debug, Clone, PartialEq)]
pub struct UnitSignature {
    dimension: UnitDimension,
    scale: f64,
    /// Net exponent of each declared substance (issue #240); empty unless the unit was read under
    /// unit definitions that declare an annotation it carries. Never holds a zero exponent.
    substances: BTreeMap<String, i8>,
}

fn combine(
    a: &BTreeMap<String, i8>,
    b: &BTreeMap<String, i8>,
    sign: i8,
) -> Result<BTreeMap<String, i8>, UnitError> {
    let mut out = a.clone();
    for (id, e) in b {
        let add = e.checked_mul(sign).ok_or(UnitError::Overflow)?;
        let entry = out.entry(id.clone()).or_insert(0);
        *entry = entry.checked_add(add).ok_or(UnitError::Overflow)?;
        if *entry == 0 {
            out.remove(id);
        }
    }
    Ok(out)
}

impl UnitSignature {
    pub fn new(dimension: UnitDimension, scale: f64) -> Result<Self, UnitError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(UnitError::BadScale {
                symbol: format!("<{dimension}>"),
            });
        }
        Ok(Self {
            dimension,
            scale,
            substances: BTreeMap::new(),
        })
    }

    pub fn dimensionless() -> Self {
        Self {
            dimension: UnitDimension::DIMENSIONLESS,
            scale: 1.0,
            substances: BTreeMap::new(),
        }
    }

    /// The same signature carrying these substance exponents (zero exponents are dropped).
    pub fn with_substances(mut self, substances: BTreeMap<String, i8>) -> Self {
        self.substances = substances.into_iter().filter(|(_, e)| *e != 0).collect();
        self
    }

    /// The same dimension and scale with no substance.
    pub fn without_substances(&self) -> Self {
        Self {
            dimension: self.dimension,
            scale: self.scale,
            substances: BTreeMap::new(),
        }
    }

    /// The net exponent of each declared substance the unit carries (issue #240).
    pub fn substances(&self) -> &BTreeMap<String, i8> {
        &self.substances
    }

    /// The dimension with its substances, for messages: `M·{morphine}`, `L^-3·N·{creatinine}`.
    pub fn kind_label(&self) -> String {
        let mut out = self.dimension.to_string();
        for (id, e) in &self.substances {
            if *e == 1 {
                out.push_str(&format!("·{{{id}}}"));
            } else {
                out.push_str(&format!("·{{{id}}}^{e}"));
            }
        }
        out
    }

    /// Same kind and the same scale within a relative tolerance: the one agreement rule every unit
    /// comparison uses, each site keeping its own tolerance.
    pub fn agrees(&self, other: &Self, relative_tolerance: f64) -> bool {
        self.is_commensurable(other) && (self.scale / other.scale - 1.0).abs() <= relative_tolerance
    }

    pub fn dimension(&self) -> UnitDimension {
        self.dimension
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn is_dimensionless(&self) -> bool {
        self.dimension.is_dimensionless()
    }

    /// Same dimension and the same substances, ignoring scale.
    pub fn is_commensurable(&self, other: &Self) -> bool {
        self.dimension == other.dimension && self.substances == other.substances
    }

    /// The factor `f` such that `x [self] = f * x [target]`.
    pub fn factor_to(&self, target: &Self) -> Result<f64, UnitError> {
        if !self.is_commensurable(target) {
            return Err(UnitError::Mismatch {
                left: self.kind_label(),
                right: target.kind_label(),
            });
        }
        Ok(self.scale / target.scale)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, UnitError> {
        Ok(Self::new(
            self.dimension.checked_mul(other.dimension)?,
            self.scale * other.scale,
        )?
        .with_substances(combine(&self.substances, &other.substances, 1)?))
    }

    pub fn div(&self, other: &Self) -> Result<Self, UnitError> {
        Ok(Self::new(
            self.dimension.checked_div(other.dimension)?,
            self.scale / other.scale,
        )?
        .with_substances(combine(&self.substances, &other.substances, -1)?))
    }

    pub fn powi(&self, n: i8) -> Result<Self, UnitError> {
        let mut substances = BTreeMap::new();
        for (id, e) in &self.substances {
            substances.insert(id.clone(), e.checked_mul(n).ok_or(UnitError::Overflow)?);
        }
        Ok(
            Self::new(self.dimension.checked_powi(n)?, self.scale.powi(n.into()))?
                .with_substances(substances),
        )
    }

    pub fn sqrt(&self) -> Result<Self, UnitError> {
        let mut substances = BTreeMap::new();
        for (id, e) in &self.substances {
            if e % 2 != 0 {
                return Err(UnitError::NoRoot {
                    dimension: self.kind_label(),
                    degree: 2,
                });
            }
            substances.insert(id.clone(), e / 2);
        }
        Ok(
            Self::new(self.dimension.checked_root(2)?, self.scale.sqrt())?
                .with_substances(substances),
        )
    }
}

/// The MANTRA-owned unit semantics interface. Implementations must be total: any input yields a
/// signature or a typed error, never a panic.
pub trait UnitEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn signature(&self, symbol: &str) -> Result<UnitSignature, UnitError>;
    /// A normalized spelling; equal canonical forms denote the same unit.
    fn canonical(&self, symbol: &str) -> Result<String, UnitError>;
}

/// The default engine: case-sensitive UCUM via `ucum-units`, with MANTRA's amount dimension.
#[derive(Debug, Clone, Copy, Default)]
pub struct UcumEngine;

pub fn engine() -> &'static dyn UnitEngine {
    static ENGINE: UcumEngine = UcumEngine;
    &ENGINE
}

fn invalid(symbol: &str, err: impl fmt::Display) -> UnitError {
    UnitError::Invalid {
        symbol: symbol.to_string(),
        reason: err.to_string(),
    }
}

impl UnitEngine for UcumEngine {
    fn name(&self) -> &'static str {
        "ucum-units (UCUM c/s)"
    }

    fn signature(&self, symbol: &str) -> Result<UnitSignature, UnitError> {
        if symbol.trim() != symbol || symbol.is_empty() {
            return Err(invalid(symbol, "empty or padded with whitespace"));
        }
        let analysis = ucum::analyze(symbol).map_err(|e| invalid(symbol, e))?;
        if analysis.is_special {
            return Err(UnitError::NonMultiplicative {
                symbol: symbol.to_string(),
                kind: "special unit",
            });
        }
        if analysis.offset != 0.0 {
            return Err(UnitError::NonMultiplicative {
                symbol: symbol.to_string(),
                kind: "affine offset",
            });
        }
        if !(analysis.factor.is_finite() && analysis.factor > 0.0) {
            return Err(UnitError::BadScale {
                symbol: symbol.to_string(),
            });
        }
        let mut exps = [0i8; NDIM];
        exps[..7].copy_from_slice(&analysis.dimension.0);
        exps[AMOUNT] = amount_exponent(symbol)?;
        Ok(UnitSignature {
            dimension: UnitDimension(exps),
            scale: analysis.factor,
            substances: BTreeMap::new(),
        })
    }

    fn canonical(&self, symbol: &str) -> Result<String, UnitError> {
        self.signature(symbol)?;
        ucum::canonical(symbol).map_err(|e| invalid(symbol, e))
    }
}

/// One annotated simple unit in a UCUM code: `mg2{morphine}` in `mg2{morphine}/L`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotatedAtom {
    /// The annotation's text, without braces.
    pub annotation: String,
    /// The simple unit the annotation follows, with its exponent (`mg2`); empty for a bare
    /// annotation such as `{au}`.
    pub atom: String,
    /// `+1` where the atom multiplies, `-1` where it divides (after parentheses are resolved).
    pub sign: i8,
}

#[derive(Default)]
struct Tally {
    amount: i32,
    annotations: Vec<AnnotatedAtom>,
}

/// Net exponent of mole-family atoms (`mol`, `eq`, `osm`, with SI prefixes) in a UCUM code that
/// `ucum` has already validated. UCUM makes these dimensionless numbers; MANTRA does not.
fn amount_exponent(symbol: &str) -> Result<i8, UnitError> {
    let tally = tally(symbol)?;
    i8::try_from(tally.amount).map_err(|_| UnitError::Overflow)
}

/// Every annotated simple unit of a valid UCUM code, in order, with the sign of its position.
pub fn annotated_atoms(symbol: &str) -> Result<Vec<AnnotatedAtom>, UnitError> {
    engine().signature(symbol)?;
    Ok(tally(symbol)?.annotations)
}

fn tally(symbol: &str) -> Result<Tally, UnitError> {
    let chars: Vec<char> = symbol.chars().collect();
    let mut pos = 0;
    let mut out = Tally::default();
    parse_term(&chars, &mut pos, symbol, 1, &mut out)?;
    if pos != chars.len() {
        return Err(invalid(symbol, "unbalanced parentheses"));
    }
    Ok(out)
}

fn parse_term(
    c: &[char],
    pos: &mut usize,
    sym: &str,
    sign: i32,
    out: &mut Tally,
) -> Result<(), UnitError> {
    if c.get(*pos) == Some(&'/') {
        *pos += 1;
        parse_component(c, pos, sym, -sign, out)?;
    } else {
        parse_component(c, pos, sym, sign, out)?;
    }
    loop {
        match c.get(*pos) {
            Some('.') => {
                *pos += 1;
                parse_component(c, pos, sym, sign, out)?;
            }
            Some('/') => {
                *pos += 1;
                parse_component(c, pos, sym, -sign, out)?;
            }
            _ => return Ok(()),
        }
    }
}

fn parse_component(
    c: &[char],
    pos: &mut usize,
    sym: &str,
    sign: i32,
    out: &mut Tally,
) -> Result<(), UnitError> {
    if c.get(*pos) == Some(&'(') {
        *pos += 1;
        parse_term(c, pos, sym, sign, out)?;
        if c.get(*pos) != Some(&')') {
            return Err(invalid(sym, "unbalanced parentheses"));
        }
        *pos += 1;
        return Ok(());
    }
    // A simple unit runs to the next operator or parenthesis, skipping `[..]` and `{..}` bodies.
    let start = *pos;
    while let Some(&ch) = c.get(*pos) {
        match ch {
            '[' | '{' => {
                let close = if ch == '[' { ']' } else { '}' };
                while c.get(*pos).is_some_and(|x| *x != close) {
                    *pos += 1;
                }
                *pos += 1;
            }
            '.' | '/' | '(' | ')' => break,
            _ => *pos += 1,
        }
    }
    let token: String = c[start..(*pos).min(c.len())].iter().collect();
    out.amount += sign * atom_amount(&token);
    if let (Some(open), Some(close)) = (token.find('{'), token.rfind('}')) {
        if open < close {
            out.annotations.push(AnnotatedAtom {
                annotation: token[open + 1..close].to_string(),
                atom: token[..open].to_string(),
                sign: if sign < 0 { -1 } else { 1 },
            });
        }
    }
    Ok(())
}

const PREFIXES: [&str; 20] = [
    "", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "da", "d", "c", "m", "u", "n", "p", "f", "a",
    "z",
];

fn atom_amount(token: &str) -> i32 {
    // Strip a trailing annotation, then a trailing signed integer exponent.
    let base = match token.find('{') {
        Some(i) => &token[..i],
        None => token,
    };
    if base.is_empty() || base.contains('[') || base.contains('*') || base.contains('^') {
        return 0;
    }
    let digits = base.len() - base.trim_end_matches(|ch: char| ch.is_ascii_digit()).len();
    if digits == base.len() {
        return 0; // a bare number
    }
    let (mut name, mut exp) = (&base[..base.len() - digits], 1i32);
    if digits > 0 {
        let mut num = &base[base.len() - digits..];
        if let Some(stripped) = name.strip_suffix(['-', '+']) {
            let neg = name.ends_with('-');
            name = stripped;
            exp = num.parse::<i32>().unwrap_or(1) * if neg { -1 } else { 1 };
            num = "";
        } else {
            exp = num.parse::<i32>().unwrap_or(1);
        }
        let _ = num;
    }
    let is_amount = PREFIXES.iter().any(|p| {
        name.strip_prefix(p)
            .is_some_and(|rest| matches!(rest, "mol" | "eq" | "osm"))
    }) || matches!(name, "mol" | "eq" | "osm");
    if is_amount {
        exp
    } else {
        0
    }
}

/// A value with a unit signature.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantity {
    value: f64,
    unit: UnitSignature,
}

impl Quantity {
    pub fn new(value: f64, unit: UnitSignature) -> Self {
        Self { value, unit }
    }

    /// A quantity from a value and a unit code, parsed by the default engine.
    pub fn parse(value: f64, symbol: &str) -> Result<Self, UnitError> {
        Ok(Self::new(value, engine().signature(symbol)?))
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn unit(&self) -> &UnitSignature {
        &self.unit
    }

    /// Convert to a commensurable unit.
    pub fn to(&self, target: &UnitSignature) -> Result<Self, UnitError> {
        Ok(Self::new(
            self.value * self.unit.factor_to(target)?,
            target.clone(),
        ))
    }

    /// Sum in `self`'s unit; the operands must share a dimension.
    pub fn checked_add(&self, other: &Self) -> Result<Self, UnitError> {
        let rhs = other.to(&self.unit)?;
        Ok(Self::new(self.value + rhs.value, self.unit.clone()))
    }

    pub fn checked_sub(&self, other: &Self) -> Result<Self, UnitError> {
        let rhs = other.to(&self.unit)?;
        Ok(Self::new(self.value - rhs.value, self.unit.clone()))
    }

    pub fn mul(&self, other: &Self) -> Result<Self, UnitError> {
        Ok(Self::new(
            self.value * other.value,
            self.unit.mul(&other.unit)?,
        ))
    }

    pub fn div(&self, other: &Self) -> Result<Self, UnitError> {
        Ok(Self::new(
            self.value / other.value,
            self.unit.div(&other.unit)?,
        ))
    }

    pub fn powi(&self, n: i8) -> Result<Self, UnitError> {
        Ok(Self::new(self.value.powi(n.into()), self.unit.powi(n)?))
    }

    /// The value as a pure number; fails unless the unit is dimensionless (a scaled
    /// dimensionless unit such as `%` is applied).
    pub fn dimensionless_value(&self) -> Result<f64, UnitError> {
        self.to(&UnitSignature::dimensionless()).map(|q| q.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(s: &str) -> UnitSignature {
        engine().signature(s).unwrap_or_else(|e| panic!("{e}"))
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
    }

    #[test]
    fn scale_factors_match_reference_values() {
        // Independent constants, not derived through the engine.
        for (from, to, f) in [
            ("min", "h", 1.0 / 60.0),
            ("h", "min", 60.0),
            ("mL", "L", 1e-3),
            ("mg/L", "ng/mL", 1e3),
            ("ng/mL", "mg/L", 1e-3),
            ("d", "h", 24.0),
            ("wk", "d", 7.0),
            ("mmol/L", "umol/mL", 1.0),
            ("L/h", "mL/min", 1000.0 / 60.0),
            ("mg/(L.h)", "ug/(mL.min)", 1.0 / 60.0),
        ] {
            let got = sig(from).factor_to(&sig(to)).unwrap();
            assert!(close(got, f), "{from}->{to}: {got} vs {f}");
        }
    }

    #[test]
    fn dimension_algebra_composes() {
        let rate = sig("mg/h");
        let conc = sig("mg/L");
        let cl = rate.div(&conc).unwrap(); // L/h
        assert!(cl.is_commensurable(&sig("L/h")));
        assert!(close(cl.factor_to(&sig("L/h")).unwrap(), 1.0));
        assert!(sig("L/h").is_commensurable(&sig("mL/min")));
        assert!(!sig("L").is_commensurable(&sig("h")));
        assert!(sig("m2").sqrt().unwrap().is_commensurable(&sig("m")));
        assert!(sig("m3").sqrt().is_err());
    }

    #[test]
    fn amount_of_substance_is_its_own_dimension() {
        // UCUM alone would call all of these mutually convertible dimensionless numbers or
        // (for `mg`) unrelated; MANTRA distinguishes each.
        assert!(!sig("mmol").is_commensurable(&sig("1")));
        assert!(!sig("mmol").is_commensurable(&sig("mg")));
        assert!(!sig("mol").is_commensurable(&sig("10*23")));
        assert!(sig("mmol").is_commensurable(&sig("umol")));
        assert!(!sig("mmol/L").is_commensurable(&sig("mg/L")));
        assert!(sig("mmol/L").is_commensurable(&sig("umol/mL")));
        assert_eq!(sig("mol.s-1").dimension().amount_exponent(), 1);
        assert_eq!(sig("L/mol").dimension().amount_exponent(), -1);
        assert_eq!(sig("kg/(mol.L)").dimension().amount_exponent(), -1);
        assert_eq!(sig("mol2").dimension().amount_exponent(), 2);
        assert_eq!(sig("mmol{total}/L").dimension().amount_exponent(), 1);
        assert_eq!(sig("mg").dimension().amount_exponent(), 0);
        assert!(close(sig("mmol").factor_to(&sig("umol")).unwrap(), 1000.0));
    }

    #[test]
    fn bad_and_non_multiplicative_units_are_rejected() {
        for s in [
            "",
            " ",
            "flurble",
            "mg/",
            "L + h",
            "mg/(L*h)",
            "week",
            "Cel",
            "[degF]",
            "dB",
            "[pH]",
            "(m",
            "m)",
            "half-hour",
        ] {
            assert!(engine().signature(s).is_err(), "{s:?} must be rejected");
        }
    }

    #[test]
    fn au_is_a_mass_not_arbitrary_units() {
        // `au` parses as atto-(unified atomic mass unit): a valid UCUM mass. Authors who mean
        // arbitrary units write the annotation `{au}`; UCUM's own `[arb'U]` is a special unit
        // with no conversion and is rejected.
        assert!(!sig("au").is_dimensionless());
        assert!(engine().signature("[arb'U]").is_err()); // UCUM arbitrary units are `special`
        assert!(sig("{au}").is_dimensionless());
        assert!(sig("{au}/h").is_commensurable(&sig("1/h")));
    }

    #[test]
    fn quantity_arithmetic_checks_dimensions() {
        let a = Quantity::parse(2.0, "h").unwrap();
        let b = Quantity::parse(30.0, "min").unwrap();
        let sum = a.checked_add(&b).unwrap();
        assert!(close(sum.value(), 2.5));
        assert!(a.checked_add(&Quantity::parse(1.0, "L").unwrap()).is_err());
        let dose = Quantity::parse(100.0, "mg").unwrap();
        let vol = Quantity::parse(5.0, "L").unwrap();
        let c = dose.div(&vol).unwrap().to(&sig("ng/mL")).unwrap();
        assert!(close(c.value(), 2e4));
        let pct = Quantity::parse(50.0, "%").unwrap();
        assert!(close(pct.dimensionless_value().unwrap(), 0.5));
        assert!(a.dimensionless_value().is_err());
    }

    #[test]
    fn engine_is_total_on_arbitrary_input() {
        for s in [
            "\0",
            "((((",
            "1/0",
            "m99999999999",
            "🙂",
            "{",
            "[",
            "mol{",
            "10*-",
        ] {
            let _ = engine().signature(s); // must not panic
        }
    }
}
