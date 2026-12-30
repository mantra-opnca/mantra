//! A number with its UCUM unit (issue #342). Every physiological and compound quantity is one, and
//! a reader states the unit it expects: a value in a commensurable unit is converted exactly by
//! the unit engine's scale, and one of another dimension is refused by name. No number in a PBPK
//! document is read without its unit.

use crate::refuse;
use mantra_types::units::{engine, UnitSignature};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Quantity {
    pub value: f64,
    /// A UCUM unit code (`L`, `L/h`, `mg`, `g/mol`, `1/h`, `mg/L`, `uL/min/mg`).
    pub unit: String,
}

impl Quantity {
    pub fn new(value: f64, unit: impl Into<String>) -> Self {
        Self {
            value,
            unit: unit.into(),
        }
    }

    pub fn signature(&self) -> Result<UnitSignature> {
        engine()
            .signature(&self.unit)
            .map_err(|e| refuse(format!("unit `{}`: {e}", self.unit)))
    }

    /// The value expressed in `expected`, a UCUM code of the same dimension; `what` names the
    /// quantity in a refusal. A non-finite value, an unreadable unit and a unit of another
    /// dimension are each refused by name.
    pub fn in_unit(&self, expected: &str, what: &str) -> Result<f64> {
        if !self.value.is_finite() {
            return Err(refuse(format!(
                "{what}: value {} is not finite",
                self.value
            )));
        }
        let mine = self
            .signature()
            .map_err(|e| refuse(format!("{what}: {e}")))?;
        let target = engine()
            .signature(expected)
            .map_err(|e| refuse(format!("{what}: expected unit `{expected}`: {e}")))?;
        if !mine.is_commensurable(&target) {
            return Err(refuse(format!(
                "{what}: unit `{}` is not a {} (expected a unit commensurable with `{expected}`)",
                self.unit,
                target.kind_label()
            )));
        }
        let factor = mine
            .factor_to(&target)
            .map_err(|e| refuse(format!("{what}: {e}")))?;
        Ok(self.value * factor)
    }

    /// [`Quantity::in_unit`], and the value must be strictly positive.
    pub fn positive_in_unit(&self, expected: &str, what: &str) -> Result<f64> {
        let value = self.in_unit(expected, what)?;
        if value <= 0.0 {
            return Err(refuse(format!(
                "{what}: {} {} is not positive",
                self.value, self.unit
            )));
        }
        Ok(value)
    }

    /// [`Quantity::in_unit`], and the value must not be negative.
    pub fn nonnegative_in_unit(&self, expected: &str, what: &str) -> Result<f64> {
        let value = self.in_unit(expected, what)?;
        if value < 0.0 {
            return Err(refuse(format!(
                "{what}: {} {} is negative",
                self.value, self.unit
            )));
        }
        Ok(value)
    }
}

/// A fraction in a closed or half-open unit interval, checked by name.
pub(crate) fn fraction(value: f64, what: &str, allow_zero: bool, allow_one: bool) -> Result<f64> {
    let low_ok = if allow_zero {
        value >= 0.0
    } else {
        value > 0.0
    };
    let high_ok = if allow_one { value <= 1.0 } else { value < 1.0 };
    if !(value.is_finite() && low_ok && high_ok) {
        return Err(refuse(format!(
            "{what}: {value} is not a fraction in {}0, 1{}",
            if allow_zero { "[" } else { "(" },
            if allow_one { "]" } else { ")" }
        )));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_commensurable_unit_is_converted_by_its_scale() {
        let q = Quantity::new(1.5, "mL/min");
        let per_hour = q.in_unit("L/h", "flow").unwrap();
        assert!((per_hour - 0.09).abs() < 1e-12, "{per_hour}");
    }

    #[test]
    fn another_dimension_is_refused_by_name() {
        let q = Quantity::new(70.0, "kg");
        let error = q.in_unit("L", "volume").unwrap_err().to_string();
        assert!(error.contains("volume") && error.contains("kg"), "{error}");
    }

    #[test]
    fn a_non_finite_value_is_refused() {
        let error = Quantity::new(f64::NAN, "L")
            .in_unit("L", "v")
            .unwrap_err()
            .to_string();
        assert!(error.contains("not finite"), "{error}");
    }

    #[test]
    fn fractions_hold_their_declared_interval() {
        assert!(fraction(0.0, "f", false, true).is_err());
        assert!(fraction(0.0, "f", true, true).is_ok());
        assert!(fraction(1.0, "f", true, false).is_err());
        assert!(fraction(1.0, "f", true, true).is_ok());
        assert!(fraction(1.2, "f", true, true).is_err());
    }
}
