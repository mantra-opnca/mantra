//! What is decided from a mixture (issue #322). A rule reads the combined distribution; the same
//! rule on one model alone is reported beside it, and the models' decisions are never averaged.

use mantra_evidence::mie_be::request::{BoundaryRule, MieBeRequest, MonteCarloResolution};

use crate::combine::{combine, probability, quantile_interval, Component};
use crate::report::{DecisionReading, DecisionReport, DecisionVerdict, OutputIdentity};
use crate::request::DecisionSpec;

/// `spec` on one mixture per output.
pub fn first_scenario(
    spec: &DecisionSpec,
    outputs: &[OutputIdentity],
    mixtures: &[Vec<Component<'_>>],
) -> DecisionReport {
    let DecisionSpec::FirstScenario {
        threshold,
        direction,
        minimum_probability,
        monte_carlo_multiplier,
    } = spec;
    let read: Vec<DecisionReading> = outputs
        .iter()
        .zip(mixtures)
        .map(|(output, components)| {
            let (value, error, bound, met) = match minimum_probability {
                Some(minimum) => {
                    let (p, error) = probability(components, |v| direction.holds(v, *threshold));
                    (p, Some(error), *minimum, p >= *minimum)
                }
                None => {
                    let found = combine(components, 0.5);
                    let met = direction.holds(found.mean, *threshold);
                    (found.mean, found.mean_monte_carlo_error, *threshold, met)
                }
            };
            let resolved = error.is_none_or(|error| {
                error == 0.0 || (value - bound).abs() >= monte_carlo_multiplier * error
            });
            DecisionReading {
                output: output.id.clone(),
                value,
                monte_carlo_error: error,
                verdict: match (resolved, met) {
                    (false, _) => DecisionVerdict::Indeterminate,
                    (true, true) => DecisionVerdict::Met,
                    (true, false) => DecisionVerdict::NotMet,
                },
            }
        })
        .collect();
    // The first scenario that is met decides; one before it that is not resolved could have.
    let first = read
        .iter()
        .find(|reading| reading.verdict != DecisionVerdict::NotMet);
    let (verdict, scenario, reason) = match first {
        None => (
            DecisionVerdict::NotMet,
            None,
            "no scenario meets the threshold".to_string(),
        ),
        Some(reading) if reading.verdict == DecisionVerdict::Met => (
            DecisionVerdict::Met,
            Some(reading.output.clone()),
            format!("`{}` is the first scenario that meets it", reading.output),
        ),
        Some(reading) => (
            DecisionVerdict::Indeterminate,
            None,
            format!(
                "`{}` is within {monte_carlo_multiplier} Monte Carlo standard errors of its bound",
                reading.output
            ),
        ),
    };
    DecisionReport {
        verdict,
        scenario,
        reason,
        read,
    }
}

/// The bioequivalence rule of `request` on one mixture of geometric mean ratios per metric:
/// every primary metric's interval inside the limits.
pub fn bioequivalence(
    request: &MieBeRequest,
    outputs: &[OutputIdentity],
    mixtures: &[Vec<Component<'_>>],
) -> DecisionReport {
    let limits = request.limits;
    let level = request.interval.confidence_level;
    let mut read = Vec::new();
    let mut overall = DecisionVerdict::Met;
    let mut reasons = Vec::new();
    for ((metric, output), components) in request.metrics.iter().zip(outputs).zip(mixtures) {
        let found = combine(components, level);
        let inside = match limits.boundary {
            BoundaryRule::Exclusive => found.lower > limits.lower && found.upper < limits.upper,
            BoundaryRule::Inclusive => found.lower >= limits.lower && found.upper <= limits.upper,
        };
        let tail = 0.5 * (1.0 - level);
        let (lower_low, lower_high) =
            quantile_interval(components, tail, request.monte_carlo.level);
        let (upper_low, upper_high) =
            quantile_interval(components, 1.0 - tail, request.monte_carlo.level);
        // Outside on one side past the Monte Carlo error, whatever the other side leaves open.
        let outside = lower_high.is_some_and(|high| high < limits.lower)
            || upper_low.is_some_and(|low| low > limits.upper);
        let unresolved = lower_low.is_none_or(|low| low <= limits.lower)
            && lower_high.is_none_or(|high| high >= limits.lower)
            || upper_low.is_none_or(|low| low <= limits.upper)
                && upper_high.is_none_or(|high| high >= limits.upper);
        let required = matches!(
            request.monte_carlo.resolution,
            MonteCarloResolution::Required
        );
        let verdict = if required && unresolved && !outside {
            DecisionVerdict::Indeterminate
        } else if inside {
            DecisionVerdict::Met
        } else {
            DecisionVerdict::NotMet
        };
        if metric.primary {
            // One failed metric decides, whatever another leaves open.
            overall = match (overall, verdict) {
                (DecisionVerdict::NotMet, _) | (_, DecisionVerdict::NotMet) => {
                    DecisionVerdict::NotMet
                }
                (DecisionVerdict::Indeterminate, _) | (_, DecisionVerdict::Indeterminate) => {
                    DecisionVerdict::Indeterminate
                }
                _ => DecisionVerdict::Met,
            };
            reasons.push(format!(
                "`{}`: {:.0}% interval {:.4} to {:.4} against {} to {}",
                output.id,
                100.0 * level,
                found.lower,
                found.upper,
                limits.lower,
                limits.upper
            ));
        }
        let to_lower = (found.lower / limits.lower).abs();
        let to_upper = (limits.upper / found.upper).abs();
        read.push(DecisionReading {
            output: output.id.clone(),
            value: if to_lower < to_upper {
                found.lower
            } else {
                found.upper
            },
            monte_carlo_error: None,
            verdict,
        });
    }
    DecisionReport {
        verdict: overall,
        scenario: None,
        reason: reasons.join("; "),
        read,
    }
}
