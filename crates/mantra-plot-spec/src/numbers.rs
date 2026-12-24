//! How numbers are written on an axis or a colour bar (issue #471): a theme's `numbers`, or one
//! scale's own.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a digit count counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DigitRule {
    /// Digits after the decimal point, 0 to 12.
    Fixed,
    /// Significant digits, 1 to 15.
    Significant,
}

/// A digit count and what it counts: `{"rule": "fixed", "count": 2}` writes `2.50`,
/// `{"rule": "significant", "count": 2}` writes `2.5`. In scientific notation both count the
/// digits of the part before the exponent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Digits {
    pub rule: DigitRule,
    /// How many digits: after the decimal point under `fixed`, in all under `significant`.
    pub count: u8,
}

/// How the numbers of an axis's ticks and of a colour bar are written. The numbers inside a
/// figure's notes, forest rows and tile texts are words the builder wrote before a theme was
/// chosen, and are not changed.
///
/// Two different values of one axis or colour bar never get one label: where the declared digits
/// would write two of them alike, every label of that axis takes the fewest more digits that tell
/// them apart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct NumberFormat {
    /// The digits written; absent is as many as the tick step needs (or the value, on a
    /// logarithmic axis or a colour bar).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digits: Option<Digits>,
    /// A value whose size is below this is written in scientific notation (`2.5e-5`); absent is
    /// 0.001, and 0 writes no small value so.
    pub scientific_below: f64,
    /// A value whose size is this or more is written in scientific notation (`1e6`); absent is
    /// 100000, and 1e300 writes no large value so.
    pub scientific_from: f64,
    /// Whether zeros at the end of the decimals are written: `true` writes them always (`0.0`
    /// beside `2.5`), `false` never (`5` beside `2.5`). Absent writes them beside a tick step's
    /// decimals and declared digits, never on zero itself or before an exponent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trailing_zeros: Option<bool>,
    /// The one character written between groups of three digits before the decimal point, such as
    /// `,` or a space; absent or empty writes none.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub thousands: String,
}

impl Default for NumberFormat {
    fn default() -> Self {
        Self {
            digits: None,
            scientific_below: 1e-3,
            scientific_from: 1e5,
            trailing_zeros: None,
            thousands: String::new(),
        }
    }
}

impl NumberFormat {
    /// The renderer's own rule: the default, which a theme file does not write, so a theme's
    /// digest does not move with it.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Every problem with the format, each named by its member.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(d) = self.digits {
            let allowed = match d.rule {
                DigitRule::Fixed => 0..=12,
                DigitRule::Significant => 1..=15,
            };
            if !allowed.contains(&d.count) {
                out.push(format!(
                    "digits.count: {} is not from {} to {}",
                    d.count,
                    allowed.start(),
                    allowed.end()
                ));
            }
        }
        let (below, from) = (self.scientific_below, self.scientific_from);
        if !(below.is_finite() && below >= 0.0) {
            out.push(format!("scientific_below: {below} is not zero or more"));
        }
        if !(from.is_finite() && from > 0.0) {
            out.push(format!("scientific_from: {from} is not positive"));
        } else if below > from {
            out.push(format!(
                "scientific_below: {below} is above scientific_from, {from}"
            ));
        }
        let mut separator = self.thousands.chars();
        if let Some(c) = separator.next() {
            if separator.next().is_some() {
                out.push(format!(
                    "thousands: `{}` is more than one character",
                    self.thousands
                ));
            } else if c.is_alphanumeric() || c.is_control() || matches!(c, '.' | '-' | '+') {
                out.push(format!(
                    "thousands: `{}` would read as part of the number",
                    c.escape_default()
                ));
            }
        }
        out
    }
}
