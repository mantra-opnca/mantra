//! The regimen a steady-state reset sets the state to (issue #495,
//! `docs/reset-steady-state-conventions.md`): the periodic state reached after an unending history
//! of one dose every `interval`, the last implied dose one interval before the reset. It is part of
//! the event document (`{"kind": "reset", "steady_state": {...}}`); the model package and the
//! runtime policy are unchanged. Nothing is defaulted: what a reset does to the state in force
//! (`mode`) and whether it reads values that vary (`history`) are stated.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What the reset does to the state in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SteadyStateMode {
    /// Every compartment takes the periodic state, and what earlier doses left running or on its
    /// way is cancelled (`SS = 1`).
    Replace,
    /// The periodic state is added to the state in force, and earlier doses continue (`SS = 2`).
    /// Superposition, so defined for a linear system alone.
    Add,
}

/// What the implied doses met, where something the periodic state reads varies in the subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SteadyStateHistory {
    /// The values in force at the reset hold for the whole implied history.
    HeldAtRecord,
}

/// The periodic state of a regimen.
///
/// With an `interval`, the implied doses are given at every `interval` before the reset's time,
/// the last one interval before it. Each arrives its lag after it is given, and an infusion among
/// them that has not ended by the reset continues after it. The dose of the row itself is a record
/// of its own.
///
/// Without an `interval`, `rate` alone is a constant infusion that has run for ever and ends at the
/// reset: the state is the equilibrium under it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateRegimen {
    /// The route of the implied doses.
    pub administration: crate::DoseAdministration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bioavailability: Option<f64>,
    /// The time between two implied doses, in the event time unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
    pub mode: SteadyStateMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<SteadyStateHistory>,
}

impl SteadyStateRegimen {
    /// Every number finite and of its sign, and a constant infusion a rate alone; refusals name
    /// the field.
    pub fn validate(&self) -> crate::Result<()> {
        let invalid = |message: String| Err(crate::MantraError::Validation(message));
        for (name, value) in [
            ("amount", self.amount),
            ("rate", self.rate),
            ("duration", self.duration),
            ("interval", self.interval),
        ] {
            if let Some(value) = value.filter(|value| !value.is_finite() || *value <= 0.0) {
                return invalid(format!(
                    "a steady-state reset's {name} must be positive and finite; got {value}"
                ));
            }
        }
        if let Some(lag) = self.lag.filter(|lag| !lag.is_finite() || *lag < 0.0) {
            return invalid(format!(
                "a steady-state reset's lag must be non-negative and finite; got {lag}"
            ));
        }
        if let Some(f) = self
            .bioavailability
            .filter(|f| !f.is_finite() || *f <= 0.0 || *f > 1.0)
        {
            return invalid(format!(
                "a steady-state reset's bioavailability must lie in (0, 1]; got {f}"
            ));
        }
        let Some(interval) = self.interval else {
            if self.amount.is_some() || self.duration.is_some() || self.lag.is_some() {
                return invalid(
                    "a steady-state reset without an interval is a constant infusion: it states a \
                     rate, and no amount, duration or lag"
                        .into(),
                );
            }
            return Ok(());
        };
        if let Some(lag) = self.lag.filter(|lag| *lag >= interval) {
            return invalid(format!(
                "a steady-state reset's lag {lag} is not shorter than its interval {interval}: \
                 implied doses would still be on their way at the reset (issue #495, decision 7)"
            ));
        }
        if let (Some(amount), Some(rate), Some(duration)) = (self.amount, self.rate, self.duration)
        {
            let implied = rate * duration;
            if (amount - implied).abs() > 1e-9 * amount.abs().max(implied.abs()).max(1.0) {
                return invalid(
                    "a steady-state reset's amount, rate and duration are inconsistent".into(),
                );
            }
        }
        if self.amount.is_none() && (self.rate.is_some() != self.duration.is_some()) {
            return invalid(
                "a steady-state reset that states a rate or a duration alone needs a second of \
                 amount, rate and duration"
                    .into(),
            );
        }
        self.running_at_reset().map(drop)
    }
}

/// How far into its cycle a regimen is at the reset, and what is still running, on values.
impl SteadyStateRegimen {
    /// The rate and duration of one implied infusion before bioavailability, or `None` for an
    /// instantaneous dose. A constant infusion has a rate and no duration of its own.
    pub fn infusion(&self) -> Option<(f64, f64)> {
        match (self.amount, self.rate, self.duration) {
            (_, Some(rate), Some(duration)) => Some((rate, duration)),
            (Some(amount), Some(rate), None) => Some((rate, amount / rate)),
            (Some(amount), None, Some(duration)) => Some((amount / duration, duration)),
            _ => None,
        }
    }

    /// The rate and the time left of each implied infusion that has not ended at the reset, the
    /// most recent first, where the event states them.
    pub fn running_at_reset(&self) -> crate::Result<Vec<(f64, f64)>> {
        let (Some(interval), Some((rate, duration))) = (self.interval, self.infusion()) else {
            return Ok(Vec::new());
        };
        let rate = rate * self.bioavailability.unwrap_or(1.0);
        Ok(running(duration, interval, self.lag.unwrap_or(0.0))?
            .into_iter()
            .map(|(remaining, _)| (rate, remaining))
            .collect())
    }
}

/// The most implied infusions one periodic state may have running at once.
const MAX_OVERLAP: f64 = 10_000.0;

/// The time left, and the intervals back, of each implied infusion of `duration` still running at
/// the reset, given `lag` after its nominal time: the dose `j + 1` intervals back arrived
/// `(j + 1) interval - lag` before the reset.
pub fn running(duration: f64, interval: f64, lag: f64) -> crate::Result<Vec<(f64, usize)>> {
    if duration / interval > MAX_OVERLAP {
        return Err(crate::MantraError::Validation(format!(
            "a steady-state reset's infusion of {duration} overlaps itself more than \
             {MAX_OVERLAP} times at an interval of {interval}"
        )));
    }
    let mut running = Vec::new();
    for back in 0.. {
        let age = (back as f64 + 1.0) * interval - lag;
        let remaining = duration - age;
        if remaining <= 0.0 {
            break;
        }
        running.push((remaining, back));
    }
    Ok(running)
}
