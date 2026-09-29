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
//! Converting mass to moles needs a declared molar mass, which is not implied by a unit code.
//! Offset and logarithmic units (`Cel`, `[degF]`, `dB`, `[pH]`) are rejected: an affine map is
//! not a scale factor and cannot be applied to a rate, a covariance or a derivative.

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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitSignature {
    dimension: UnitDimension,
    scale: f64,
}

impl UnitSignature {
    pub fn new(dimension: UnitDimension, scale: f64) -> Result<Self, UnitError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(UnitError::BadScale {
                symbol: format!("<{dimension}>"),
            });
        }
        Ok(Self { dimension, scale })
    }

    pub fn dimensionless() -> Self {
        Self {
            dimension: UnitDimension::DIMENSIONLESS,
            scale: 1.0,
        }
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

    /// Same dimension, ignoring scale.
    pub fn is_commensurable(&self, other: &Self) -> bool {
        self.dimension == other.dimension
    }

    /// The factor `f` such that `x [self] = f * x [target]`.
    pub fn factor_to(&self, target: &Self) -> Result<f64, UnitError> {
        if !self.is_commensurable(target) {
            return Err(UnitError::Mismatch {
                left: self.dimension.to_string(),
                right: target.dimension.to_string(),
            });
        }
        Ok(self.scale / target.scale)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, UnitError> {
        Self::new(
            self.dimension.checked_mul(other.dimension)?,
            self.scale * other.scale,
        )
    }

    pub fn div(&self, other: &Self) -> Result<Self, UnitError> {
        Self::new(
            self.dimension.checked_div(other.dimension)?,
            self.scale / other.scale,
        )
    }

    pub fn powi(&self, n: i8) -> Result<Self, UnitError> {
        Self::new(self.dimension.checked_powi(n)?, self.scale.powi(n.into()))
    }

    pub fn sqrt(&self) -> Result<Self, UnitError> {
        Self::new(self.dimension.checked_root(2)?, self.scale.sqrt())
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
        })
    }

    fn canonical(&self, symbol: &str) -> Result<String, UnitError> {
        self.signature(symbol)?;
        ucum::canonical(symbol).map_err(|e| invalid(symbol, e))
    }
}

/// Net exponent of mole-family atoms (`mol`, `eq`, `osm`, with SI prefixes) in a UCUM code that
/// `ucum` has already validated. UCUM makes these dimensionless numbers; MANTRA does not.
fn amount_exponent(symbol: &str) -> Result<i8, UnitError> {
    let chars: Vec<char> = symbol.chars().collect();
    let mut pos = 0;
    let e = parse_term(&chars, &mut pos, symbol)?;
    if pos != chars.len() {
        return Err(invalid(symbol, "unbalanced parentheses"));
    }
    i8::try_from(e).map_err(|_| UnitError::Overflow)
}

fn parse_term(c: &[char], pos: &mut usize, sym: &str) -> Result<i32, UnitError> {
    let mut total = 0i32;
    if c.get(*pos) == Some(&'/') {
        *pos += 1;
        total -= parse_component(c, pos, sym)?;
    } else {
        total += parse_component(c, pos, sym)?;
    }
    loop {
        match c.get(*pos) {
            Some('.') => {
                *pos += 1;
                total += parse_component(c, pos, sym)?;
            }
            Some('/') => {
                *pos += 1;
                total -= parse_component(c, pos, sym)?;
            }
            _ => return Ok(total),
        }
    }
}

fn parse_component(c: &[char], pos: &mut usize, sym: &str) -> Result<i32, UnitError> {
    if c.get(*pos) == Some(&'(') {
        *pos += 1;
        let inner = parse_term(c, pos, sym)?;
        if c.get(*pos) != Some(&')') {
            return Err(invalid(sym, "unbalanced parentheses"));
        }
        *pos += 1;
        return Ok(inner);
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
    Ok(atom_amount(&token))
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
            *target,
        ))
    }

    /// Sum in `self`'s unit; the operands must share a dimension.
    pub fn checked_add(&self, other: &Self) -> Result<Self, UnitError> {
        let rhs = other.to(&self.unit)?;
        Ok(Self::new(self.value + rhs.value, self.unit))
    }

    pub fn checked_sub(&self, other: &Self) -> Result<Self, UnitError> {
        let rhs = other.to(&self.unit)?;
        Ok(Self::new(self.value - rhs.value, self.unit))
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
