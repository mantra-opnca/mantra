//! The MIE decision (issue #237): each metric's empirical interval of the GMR across draws, the
//! Monte Carlo uncertainty of its endpoints, and the declared rule.
//!
//! For confidence level `1 - 2 alpha` the interval is `[Q_alpha, Q_{1-alpha}]` of the draws'
//! GMRs, by the declared Hyndman-Fan definition, over the draws with a GMR. A metric passes when
//! both endpoints lie inside the limits under the declared boundary rule; the hypotheses are
//! `H0: ln GMR <= ln L or ln GMR >= ln U` against `H1: ln L < ln GMR < ln U`, decided by interval
//! containment. No p-value is formed: the interval is a percentile interval, not a test statistic.
//!
//! The Monte Carlo interval of an endpoint `Q_p` is the distribution-free order-statistic
//! interval `[X_(l), X_(u)]` of `n` draws, `l` and `u` the binomial ranks that cover `Q_p` with at
//! least the declared level (each rank's tail probability from the regularized incomplete beta
//! function, `P(Bin(n, p) <= k) = I_{1-p}(n - k, k + 1)`). Where either rank falls outside the
//! sample there are too few draws to bound it, and the interval is open on that side.

use mantra_types::quantile::quantile_sorted;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::kernel::DrawResult;
use crate::mie_be::request::{BoundaryRule, MieBeRequest, MonteCarloResolution};

/// A decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail,
    Indeterminate,
}

/// The Monte Carlo interval of one endpoint of the GMR interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointUncertainty {
    /// `None` when the draws are too few to bound the endpoint on that side.
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub level: f64,
}

/// One metric's interval and decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricDecision {
    pub metric: String,
    pub primary: bool,
    /// Draws requested (the ensemble's members), with a GMR, and without one (a failed draw or a
    /// failed pair).
    pub draws_requested: usize,
    pub draws_successful: usize,
    pub draws_failed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// The median GMR across draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower_monte_carlo: Option<EndpointUncertainty>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper_monte_carlo: Option<EndpointUncertainty>,
    pub verdict: Verdict,
    /// Why the verdict is what it is.
    pub reason: String,
}

/// The overall decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OverallDecision {
    pub verdict: Verdict,
    pub reason: String,
    pub hypotheses: String,
    pub rule: String,
}

/// `P(Bin(n, p) <= k)`.
fn binomial_cdf(k: i64, n: usize, p: f64) -> f64 {
    if k < 0 {
        return 0.0;
    }
    let k = k as usize;
    if k >= n {
        return 1.0;
    }
    mantra_model::special::regularized_incomplete_beta(1.0 - p, (n - k) as f64, (k + 1) as f64)
}

/// The distribution-free interval of the `p` quantile of `sorted` (`n` draws) at `level`.
pub fn order_statistic_interval(sorted: &[f64], p: f64, level: f64) -> EndpointUncertainty {
    let n = sorted.len();
    let tail = (1.0 - level) / 2.0;
    // The largest l (1-based) with P(X_(l) > Q_p) = P(Bin(n,p) <= l-1) <= tail, and the smallest
    // u with P(X_(u) < Q_p) = 1 - P(Bin(n,p) <= u-1) <= tail.
    let lower = (1..=n)
        .rev()
        .find(|&l| binomial_cdf(l as i64 - 1, n, p) <= tail)
        .map(|l| sorted[l - 1]);
    let upper = (1..=n)
        .find(|&u| 1.0 - binomial_cdf(u as i64 - 1, n, p) <= tail)
        .map(|u| sorted[u - 1]);
    EndpointUncertainty {
        lower,
        upper,
        level,
    }
}

fn inside(value: f64, limit_low: f64, limit_high: f64, rule: BoundaryRule) -> bool {
    match rule {
        BoundaryRule::Exclusive => limit_low < value && value < limit_high,
        BoundaryRule::Inclusive => limit_low <= value && value <= limit_high,
    }
}

/// Where an endpoint's Monte Carlo interval lies against a limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Above,
    Below,
    /// The interval contains the limit, or is open toward it.
    Undecided,
}

fn side(uncertainty: &EndpointUncertainty, limit: f64) -> Side {
    match (uncertainty.lower, uncertainty.upper) {
        (Some(lower), _) if lower > limit => Side::Above,
        (_, Some(upper)) if upper < limit => Side::Below,
        _ => Side::Undecided,
    }
}

/// Every metric's decision from the kernel's draws.
pub fn decide_metrics(request: &MieBeRequest, draws: &[DrawResult]) -> Vec<MetricDecision> {
    let alpha = (1.0 - request.interval.confidence_level) / 2.0;
    let limits = request.limits;
    request
        .metrics
        .iter()
        .enumerate()
        .map(|(index, metric)| {
            let mut gmrs: Vec<f64> = draws
                .iter()
                .filter_map(|draw| draw.metrics[index].gmr)
                .collect();
            gmrs.sort_by(f64::total_cmp);
            let requested = draws.len();
            let successful = gmrs.len();
            let failed = requested - successful;
            let mut decision = MetricDecision {
                metric: metric.metric.id.clone(),
                primary: metric.primary,
                draws_requested: requested,
                draws_successful: successful,
                draws_failed: failed,
                lower: None,
                upper: None,
                median: None,
                lower_monte_carlo: None,
                upper_monte_carlo: None,
                verdict: Verdict::Indeterminate,
                reason: String::new(),
            };
            if successful == 0 {
                decision.reason = "no parameter draw gave a GMR".into();
                return decision;
            }
            let quantile = |p: f64| {
                quantile_sorted(&gmrs, p, request.interval.quantile_type).expect("non-empty")
            };
            let lower = quantile(alpha);
            let upper = quantile(1.0 - alpha);
            decision.lower = Some(lower);
            decision.upper = Some(upper);
            decision.median = Some(quantile(0.5));
            let lower_mc = order_statistic_interval(&gmrs, alpha, request.monte_carlo.level);
            let upper_mc = order_statistic_interval(&gmrs, 1.0 - alpha, request.monte_carlo.level);
            let fraction = failed as f64 / requested.max(1) as f64;
            let contained = inside(lower, limits.lower, limits.upper, limits.boundary)
                && inside(upper, limits.lower, limits.upper, limits.boundary);
            // Containment is `lower > L` and `upper < U`: a pass is resolved when the lower
            // endpoint's Monte Carlo interval lies above L and the upper's below U, a failure
            // when either lies on the wrong side, and nothing else is resolved.
            let lower_side = side(&lower_mc, limits.lower);
            let upper_side = side(&upper_mc, limits.upper);
            let resolved = (lower_side == Side::Above && upper_side == Side::Below)
                || lower_side == Side::Below
                || upper_side == Side::Above;
            let unresolved =
                request.monte_carlo.resolution == MonteCarloResolution::Required && !resolved;
            decision.lower_monte_carlo = Some(lower_mc);
            decision.upper_monte_carlo = Some(upper_mc);
            (decision.verdict, decision.reason) =
                if fraction > request.failures.max_failed_draw_fraction {
                    (
                        Verdict::Indeterminate,
                        format!(
                            "{failed} of {requested} draws have no GMR, more than the declared \
                         maximum fraction {}",
                            request.failures.max_failed_draw_fraction
                        ),
                    )
                } else if unresolved {
                    (
                    Verdict::Indeterminate,
                    "an interval endpoint's Monte Carlo interval contains an equivalence limit: \
                     more draws are required to decide"
                        .into(),
                )
                } else if contained {
                    (
                        Verdict::Pass,
                        format!(
                            "the {:.0}% interval [{lower:.6}, {upper:.6}] lies within [{}, {}]",
                            100.0 * request.interval.confidence_level,
                            limits.lower,
                            limits.upper
                        ),
                    )
                } else {
                    (
                        Verdict::Fail,
                        format!(
                        "the {:.0}% interval [{lower:.6}, {upper:.6}] does not lie within [{}, \
                         {}]",
                        100.0 * request.interval.confidence_level,
                        limits.lower,
                        limits.upper
                    ),
                    )
                };
            decision
        })
        .collect()
}

/// The overall decision under the declared combination rule (every primary metric).
pub fn decide_overall(
    request: &MieBeRequest,
    metrics: &[MetricDecision],
    gate: Option<&str>,
) -> OverallDecision {
    let limits = request.limits;
    let hypotheses = format!(
        "for each primary metric, H0: ln GMR <= ln {} or ln GMR >= ln {} against H1: ln {} < ln \
         GMR < ln {}, decided by containment of the {:.0}% empirical interval across parameter \
         draws; no p-value is formed",
        limits.lower,
        limits.upper,
        limits.lower,
        limits.upper,
        100.0 * request.interval.confidence_level
    );
    let rule = format!(
        "every primary metric passes ({} boundary); a failed primary metric fails the decision; \
         otherwise an indeterminate one makes it indeterminate",
        match limits.boundary {
            BoundaryRule::Exclusive => "exclusive",
            BoundaryRule::Inclusive => "inclusive",
        }
    );
    let primary: Vec<&MetricDecision> = metrics.iter().filter(|metric| metric.primary).collect();
    let (verdict, reason) = if let Some(gate) = gate {
        (
            Verdict::Indeterminate,
            format!("the fit gate is not met: {gate}"),
        )
    } else if let Some(failed) = primary
        .iter()
        .find(|metric| metric.verdict == Verdict::Fail)
    {
        (
            Verdict::Fail,
            format!("primary metric `{}` fails", failed.metric),
        )
    } else if let Some(open) = primary
        .iter()
        .find(|metric| metric.verdict == Verdict::Indeterminate)
    {
        (
            Verdict::Indeterminate,
            format!(
                "primary metric `{}` is indeterminate: {}",
                open.metric, open.reason
            ),
        )
    } else {
        (Verdict::Pass, "every primary metric passes".into())
    };
    OverallDecision {
        verdict,
        reason,
        hypotheses,
        rule,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_order_statistic_interval_covers_its_quantile_at_its_level() {
        // 1000 uniform draws' 5% quantile: the ranks are the binomial(1000, 0.05) interval.
        let sorted: Vec<f64> = (1..=1000).map(|i| i as f64 / 1000.0).collect();
        let interval = order_statistic_interval(&sorted, 0.05, 0.95);
        let (lower, upper) = (interval.lower.unwrap(), interval.upper.unwrap());
        // Bin(1000, 0.05): mean 50, sd 6.9; a 95% interval of the rank is roughly 37..64.
        assert!(lower > 0.033 && lower < 0.040, "{lower}");
        assert!(upper > 0.062 && upper < 0.067, "{upper}");
        // Too few draws to bound the 5% quantile from below.
        let few = order_statistic_interval(&sorted[..10], 0.05, 0.95);
        assert!(few.lower.is_none());
    }
}
