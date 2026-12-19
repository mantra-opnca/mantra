//! The decision rule (issue #238): thresholds resolved once per design, then one of `prefer_a`,
//! `prefer_b` or `indeterminate` for each dataset, with the reason an indeterminate one has.

use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::{
    CompositeNull, Decision, DecisionRule, EndpointConstraint, NominalReference, StatisticSpec,
    ThresholdSpec,
};
use crate::statistic::{PairContext, StatisticValue};

/// Why a dataset is indeterminate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum IndeterminateReason {
    /// The statistic lies between the thresholds: neither model is rejected.
    NeitherRejected,
    /// The statistic lies beyond both thresholds: each model is rejected against the other.
    BothRejected,
    /// The distinguishability statistic does not exceed its threshold.
    Indistinguishable,
    /// The preferred model loses more on this endpoint than the rule allows.
    EndpointConstraint { endpoint: String },
    /// A nominal threshold's regularity is not met by this dataset's fits: a fit carries a
    /// boundary diagnostic.
    RegularityCheckFailed,
}

impl IndeterminateReason {
    pub fn word(&self) -> String {
        match self {
            Self::NeitherRejected => "neither_rejected".into(),
            Self::BothRejected => "both_rejected".into(),
            Self::Indistinguishable => "indistinguishable".into(),
            Self::EndpointConstraint { endpoint } => format!("endpoint_constraint:{endpoint}"),
            Self::RegularityCheckFailed => "regularity_check_failed".into(),
        }
    }
}

/// A dataset's decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judgement {
    pub decision: Decision,
    pub indeterminate: Option<IndeterminateReason>,
}

impl Judgement {
    fn of(decision: Decision) -> Self {
        Self {
            decision,
            indeterminate: None,
        }
    }

    fn indeterminate(reason: IndeterminateReason) -> Self {
        Self {
            decision: Decision::Indeterminate,
            indeterminate: Some(reason),
        }
    }
}

/// The calibration sample of one truth point.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSample {
    pub point: String,
    pub weight: f64,
    /// Calibration replicates asked for.
    pub requested: usize,
    /// The statistic of every replicate that has one.
    pub values: Vec<f64>,
}

/// One truth point's part in an empirical threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrationPoint {
    pub point: String,
    pub requested: usize,
    /// Replicates with a statistic: the quantile is over these, so it is conditional on the
    /// statistic existing. The evaluation's rates are not.
    pub valid: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantile: Option<f64>,
    /// The distribution-free interval of the quantile from the order statistics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

/// A threshold as resolved for one design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedThreshold {
    /// `reject_a_above`, `reject_b_below` or `distinguishable_above`.
    pub name: String,
    /// `never`, `fixed`, `nominal` or `empirical`.
    pub provider: String,
    /// Absent for `never`, and for an empirical threshold no replicate could calibrate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
    /// The nominal reference with its degrees of freedom, as `chi_square(2)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    /// How a null of several truth points was read: `plug_in`, `worst_case` or `weighted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite: Option<CompositeNull>,
    /// The probability the quantile is taken at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    /// The Monte Carlo interval of an empirical value at `interval_level`: the attaining point's
    /// under `worst_case`, absent under `weighted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_level: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration: Vec<CalibrationPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl ResolvedThreshold {
    pub(crate) fn bare(name: &str, provider: &str) -> Self {
        Self {
            name: name.into(),
            provider: provider.into(),
            value: None,
            level: None,
            reference: None,
            scenario: None,
            composite: None,
            probability: None,
            lower: None,
            upper: None,
            interval_level: None,
            calibration: Vec::new(),
            note: None,
        }
    }
}

/// Which tail a threshold cuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tail {
    Upper,
    Lower,
}

impl Tail {
    /// The tail of the named threshold: `reject_b_below` cuts the lower tail, the others the upper.
    pub fn of(name: &str) -> Self {
        if name == "reject_b_below" {
            Self::Lower
        } else {
            Self::Upper
        }
    }

    fn probability(self, level: f64) -> f64 {
        match self {
            Self::Upper => 1.0 - level,
            Self::Lower => level,
        }
    }
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

/// The weighted empirical quantile: the smallest value whose cumulative weight reaches `p`.
fn weighted_quantile(samples: &[CalibrationSample], p: f64) -> Option<f64> {
    let mut weighted: Vec<(f64, f64)> = samples
        .iter()
        .filter(|sample| !sample.values.is_empty())
        .flat_map(|sample| {
            let each = sample.weight / sample.values.len() as f64;
            sample.values.iter().map(move |value| (*value, each))
        })
        .collect();
    weighted.sort_by(|x, y| x.0.total_cmp(&y.0));
    let total: f64 = weighted.iter().map(|(_, w)| w).sum();
    let mut cumulative = 0.0;
    for (value, weight) in &weighted {
        cumulative += weight;
        if cumulative >= p * total {
            return Some(*value);
        }
    }
    weighted.last().map(|(value, _)| *value)
}

/// An empirical threshold from its calibration samples.
pub fn empirical(
    name: &str,
    scenario: &str,
    level: f64,
    composite: CompositeNull,
    samples: &[CalibrationSample],
    interval_level: f64,
) -> ResolvedThreshold {
    let tail = Tail::of(name);
    let p = tail.probability(level);
    let calibration: Vec<CalibrationPoint> = samples
        .iter()
        .map(|sample| {
            let values = sorted(&sample.values);
            let (lower, upper) =
                mantra_engine::derived_metrics::order_statistic_bounds(&values, p, interval_level);
            CalibrationPoint {
                point: sample.point.clone(),
                requested: sample.requested,
                valid: values.len(),
                quantile: quantile_sorted(&values, p, QuantileType::Type7),
                lower,
                upper,
            }
        })
        .collect();
    let mut resolved = ResolvedThreshold::bare(name, "empirical");
    resolved.level = Some(level);
    resolved.scenario = Some(scenario.into());
    resolved.composite = Some(composite);
    resolved.probability = Some(p);
    resolved.interval_level = Some(interval_level);
    match composite {
        CompositeNull::PlugIn | CompositeNull::WorstCase => {
            // Under a worst case every point must have a quantile, or the most conservative one
            // is not known.
            let attaining = if calibration.iter().all(|point| point.quantile.is_some()) {
                calibration.iter().max_by(|x, y| {
                    let (x, y) = (x.quantile.unwrap(), y.quantile.unwrap());
                    match tail {
                        Tail::Upper => x.total_cmp(&y),
                        Tail::Lower => y.total_cmp(&x),
                    }
                })
            } else {
                None
            };
            match attaining {
                Some(point) => {
                    resolved.value = point.quantile;
                    resolved.lower = point.lower;
                    resolved.upper = point.upper;
                    if composite == CompositeNull::WorstCase {
                        resolved.note = Some(format!(
                            "the most conservative quantile over the scenario's truth points, \
                             attained at `{}`; its interval is that point's and does not cover \
                             the choice of point",
                            point.point
                        ));
                    }
                }
                None => {
                    resolved.note = Some(
                        "a truth point has no calibration replicate with a statistic, so the \
                         threshold is not known"
                            .into(),
                    )
                }
            }
        }
        CompositeNull::Weighted => {
            resolved.value = weighted_quantile(samples, p);
            resolved.note = Some(
                "the quantile of the truth points' statistics pooled by their weights; no \
                 Monte Carlo interval is given for it"
                    .into(),
            );
        }
    }
    resolved.calibration = calibration;
    resolved
}

/// A threshold that needs no calibration; `None` for an empirical one.
pub fn without_calibration(
    name: &str,
    spec: &ThresholdSpec,
    statistic: &StatisticSpec,
    context: &PairContext,
) -> Result<Option<ResolvedThreshold>, String> {
    Ok(Some(match spec {
        ThresholdSpec::Never => ResolvedThreshold::bare(name, "never"),
        ThresholdSpec::Fixed { value } => {
            let mut resolved = ResolvedThreshold::bare(name, "fixed");
            resolved.value = Some(*value);
            resolved
        }
        ThresholdSpec::Nominal {
            reference, level, ..
        } => {
            let mut resolved = ResolvedThreshold::bare(name, "nominal");
            resolved.level = Some(*level);
            let tail = Tail::of(name);
            match reference {
                NominalReference::ChiSquare => {
                    let StatisticSpec::LikelihoodRatio { restricted, .. } = statistic else {
                        return Err(format!(
                            "{name}: chi_square is the likelihood_ratio statistic's reference"
                        ));
                    };
                    let df = context.degrees_of_freedom(*restricted)?;
                    let critical = mantra_model::chi_square::quantile(1.0 - level, df)
                        .map_err(|error| error.to_string())?;
                    // T is oriented to B; where B is the restricted model the likelihood-ratio
                    // statistic is -T, and B is rejected where T lies below minus the cutoff.
                    resolved.value = Some(match tail {
                        Tail::Upper => critical,
                        Tail::Lower => -critical,
                    });
                    resolved.reference = Some(format!("chi_square({df})"));
                }
                NominalReference::StandardNormal => {
                    let z = -mantra_engine::diagnostics::refined_standard_normal_quantile(*level);
                    resolved.value = Some(match tail {
                        Tail::Upper => z,
                        Tail::Lower => -z,
                    });
                    resolved.reference = Some("standard_normal".into());
                }
            }
            resolved
        }
        ThresholdSpec::Empirical { .. } => return Ok(None),
    }))
}

/// The rule with every threshold resolved, for one design.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRule {
    pub reject_a_above: ResolvedThreshold,
    pub reject_b_below: ResolvedThreshold,
    pub distinguishable_above: Option<ResolvedThreshold>,
    pub endpoint_constraints: Vec<EndpointConstraint>,
    /// Whether a threshold is nominal, so each dataset's fits are checked for regularity.
    pub checks_regularity: bool,
}

impl ResolvedRule {
    pub fn new(
        rule: &DecisionRule,
        reject_a_above: ResolvedThreshold,
        reject_b_below: ResolvedThreshold,
        distinguishable_above: Option<ResolvedThreshold>,
    ) -> Self {
        let checks_regularity = rule
            .thresholds()
            .iter()
            .any(|(_, spec)| matches!(spec, ThresholdSpec::Nominal { .. }));
        Self {
            reject_a_above,
            reject_b_below,
            distinguishable_above,
            endpoint_constraints: rule.endpoint_constraints.clone(),
            checks_regularity,
        }
    }

    pub fn thresholds(&self) -> Vec<&ResolvedThreshold> {
        [&self.reject_a_above, &self.reject_b_below]
            .into_iter()
            .chain(&self.distinguishable_above)
            .collect()
    }

    /// The threshold a rule cannot be applied without, where one has no value: an empirical one
    /// nothing calibrated.
    pub fn unresolved(&self) -> Option<&ResolvedThreshold> {
        self.thresholds()
            .into_iter()
            .find(|threshold| threshold.provider != "never" && threshold.value.is_none())
    }

    /// The decision for one dataset. `boundary` is whether either fit carries a boundary
    /// diagnostic. `Err` where the rule cannot be applied (a threshold has no value, or the
    /// statistic lacks what the rule reads): a decision failure, named.
    pub fn decide(&self, value: &StatisticValue, boundary: bool) -> Result<Judgement, String> {
        if let Some(threshold) = self.unresolved() {
            return Err(format!(
                "the threshold `{}` has no value{}",
                threshold.name,
                threshold
                    .note
                    .as_ref()
                    .map(|note| format!(": {note}"))
                    .unwrap_or_default()
            ));
        }
        if self.checks_regularity && boundary {
            return Ok(Judgement::indeterminate(
                IndeterminateReason::RegularityCheckFailed,
            ));
        }
        if let Some(threshold) = &self.distinguishable_above {
            let statistic = value
                .units
                .as_ref()
                .and_then(|units| units.variance_statistic)
                .ok_or("the dataset has no distinguishability statistic")?;
            if statistic <= threshold.value.expect("resolved") {
                return Ok(Judgement::indeterminate(
                    IndeterminateReason::Indistinguishable,
                ));
            }
        }
        let reject_a = self
            .reject_a_above
            .value
            .is_some_and(|cutoff| value.value > cutoff);
        let reject_b = self
            .reject_b_below
            .value
            .is_some_and(|cutoff| value.value < cutoff);
        let decision = match (reject_a, reject_b) {
            (true, false) => Decision::PreferB,
            (false, true) => Decision::PreferA,
            (false, false) => {
                return Ok(Judgement::indeterminate(
                    IndeterminateReason::NeitherRejected,
                ))
            }
            (true, true) => return Ok(Judgement::indeterminate(IndeterminateReason::BothRejected)),
        };
        for constraint in &self.endpoint_constraints {
            let evidence = value
                .endpoints
                .iter()
                .find(|endpoint| {
                    endpoint.endpoint == constraint.endpoint
                        || endpoint.endpoint_in_b.as_deref() == Some(&constraint.endpoint)
                })
                .ok_or_else(|| {
                    format!(
                        "the constrained endpoint `{}` is not in the endpoint evidence",
                        constraint.endpoint
                    )
                })?;
            // delta = D_A - D_B: the preferred model's harm is how much higher its own term is.
            let harm = match decision {
                Decision::PreferB => -evidence.delta,
                _ => evidence.delta,
            };
            if harm > constraint.max_harm_nll {
                return Ok(Judgement::indeterminate(
                    IndeterminateReason::EndpointConstraint {
                        endpoint: constraint.endpoint.clone(),
                    },
                ));
            }
        }
        Ok(Judgement::of(decision))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(t: f64) -> StatisticValue {
        StatisticValue {
            value: t,
            nll_a: 0.0,
            nll_b: 0.0,
            units: None,
            endpoints: Vec::new(),
            shared_delta: None,
            endpoints_unavailable: None,
            map_parts: None,
        }
    }

    fn fixed(name: &str, cutoff: f64) -> ResolvedThreshold {
        let mut resolved = ResolvedThreshold::bare(name, "fixed");
        resolved.value = Some(cutoff);
        resolved
    }

    fn rule(above: f64, below: f64) -> ResolvedRule {
        ResolvedRule {
            reject_a_above: fixed("reject_a_above", above),
            reject_b_below: fixed("reject_b_below", below),
            distinguishable_above: None,
            endpoint_constraints: Vec::new(),
            checks_regularity: false,
        }
    }

    #[test]
    fn the_three_states_and_both_indeterminate_reasons() {
        // An indifference region between -1 and 2.
        let apart = rule(2.0, -1.0);
        let decide = |r: &ResolvedRule, t: f64| r.decide(&value(t), false).unwrap();
        assert_eq!(decide(&apart, 2.5).decision, Decision::PreferB);
        assert_eq!(decide(&apart, -1.5).decision, Decision::PreferA);
        assert_eq!(
            decide(&apart, 0.0).indeterminate,
            Some(IndeterminateReason::NeitherRejected)
        );
        // The thresholds themselves reject nothing: the inequalities are strict.
        assert_eq!(decide(&apart, 2.0).decision, Decision::Indeterminate);
        assert_eq!(decide(&apart, -1.0).decision, Decision::Indeterminate);
        // Crossed thresholds: between them each model is rejected against the other.
        let crossed = rule(-1.0, 2.0);
        assert_eq!(
            decide(&crossed, 0.0).indeterminate,
            Some(IndeterminateReason::BothRejected)
        );
        assert_eq!(decide(&crossed, 3.0).decision, Decision::PreferB);
        assert_eq!(decide(&crossed, -3.0).decision, Decision::PreferA);
        // Swapping the roles of the thresholds is not the same rule.
        assert_ne!(decide(&apart, 0.0), decide(&crossed, 3.0));
    }

    #[test]
    fn a_side_that_never_rejects_and_a_threshold_without_a_value() {
        let mut one_sided = rule(3.84, 0.0);
        one_sided.reject_b_below = ResolvedThreshold::bare("reject_b_below", "never");
        assert_eq!(
            one_sided.decide(&value(4.0), false).unwrap().decision,
            Decision::PreferB
        );
        assert_eq!(
            one_sided.decide(&value(-50.0), false).unwrap().decision,
            Decision::Indeterminate
        );
        let mut uncalibrated = rule(0.0, 0.0);
        uncalibrated.reject_a_above = ResolvedThreshold::bare("reject_a_above", "empirical");
        let error = uncalibrated.decide(&value(1.0), false).unwrap_err();
        assert!(error.contains("`reject_a_above` has no value"), "{error}");
    }

    #[test]
    fn a_nominal_rule_judges_no_dataset_whose_fit_is_at_a_boundary() {
        let mut nominal = rule(3.84, 3.84);
        nominal.checks_regularity = true;
        assert_eq!(
            nominal.decide(&value(10.0), true).unwrap().indeterminate,
            Some(IndeterminateReason::RegularityCheckFailed)
        );
        assert_eq!(
            nominal.decide(&value(10.0), false).unwrap().decision,
            Decision::PreferB
        );
    }

    #[test]
    fn an_endpoint_constraint_reads_the_harm_to_the_preferred_model() {
        let mut constrained = rule(0.0, 0.0);
        constrained.endpoint_constraints = vec![EndpointConstraint {
            endpoint: "pd".into(),
            max_harm_nll: 1.0,
        }];
        let with = |t: f64, pd_delta: f64| {
            let mut v = value(t);
            v.endpoints = vec![
                crate::statistic::EndpointEvidence {
                    endpoint: "pk".into(),
                    endpoint_in_b: None,
                    a_data_nll: 0.0,
                    b_data_nll: 0.0,
                    delta: t - pd_delta,
                },
                crate::statistic::EndpointEvidence {
                    endpoint: "pd".into(),
                    endpoint_in_b: None,
                    a_data_nll: 0.0,
                    b_data_nll: 0.0,
                    delta: pd_delta,
                },
            ];
            v
        };
        // B preferred overall, but B's pd term is 3 nats higher than A's: harm 3 > 1.
        let harmed = constrained.decide(&with(5.0, -3.0), false).unwrap();
        assert_eq!(
            harmed.indeterminate,
            Some(IndeterminateReason::EndpointConstraint {
                endpoint: "pd".into()
            })
        );
        // The same pd term is no harm to A when A is preferred.
        let fine = constrained.decide(&with(-5.0, -3.0), false).unwrap();
        assert_eq!(fine.decision, Decision::PreferA);
        // Within the allowance.
        let within = constrained.decide(&with(5.0, -0.5), false).unwrap();
        assert_eq!(within.decision, Decision::PreferB);
        // A constrained endpoint that is not in the evidence is a failure, not a pass.
        assert!(constrained.decide(&value(5.0), false).is_err());
    }

    #[test]
    fn an_empirical_threshold_is_the_tail_s_quantile_with_its_order_statistic_interval() {
        let values: Vec<f64> = (1..=1000).map(f64::from).collect();
        let sample = |values: Vec<f64>| CalibrationSample {
            point: "declared".into(),
            weight: 1.0,
            requested: 1000,
            values,
        };
        let upper = empirical(
            "reject_a_above",
            "null",
            0.05,
            CompositeNull::PlugIn,
            &[sample(values.clone())],
            0.95,
        );
        // Type 7 at p = 0.95 of 1..=1000: 1 + 0.95 * 999.
        assert!((upper.value.unwrap() - 950.05).abs() < 1e-9);
        assert_eq!(upper.probability, Some(0.95));
        let (lower, higher) = (upper.lower.unwrap(), upper.upper.unwrap());
        assert!(lower < 950.05 && 950.05 < higher, "{lower} {higher}");
        // Binomial(1000, 0.95): sd 6.9, so the 95% interval is about 13.5 ranks either side.
        assert!((936.0..=938.0).contains(&lower), "{lower}");
        assert!((963.0..=965.0).contains(&higher), "{higher}");
        let lower_tail = empirical(
            "reject_b_below",
            "null",
            0.05,
            CompositeNull::PlugIn,
            &[sample(values)],
            0.95,
        );
        assert!((lower_tail.value.unwrap() - 50.95).abs() < 1e-9);
        // A sample that calibrated nothing gives no value, and says so.
        let none = empirical(
            "reject_a_above",
            "null",
            0.05,
            CompositeNull::PlugIn,
            &[sample(Vec::new())],
            0.95,
        );
        assert!(none.value.is_none() && none.note.is_some());
        assert_eq!(none.calibration[0].valid, 0);
    }

    #[test]
    fn a_worst_case_null_takes_the_most_conservative_point_in_each_tail() {
        let point = |id: &str, shift: f64| CalibrationSample {
            point: id.into(),
            weight: 1.0,
            requested: 100,
            values: (1..=100).map(|i| f64::from(i) + shift).collect(),
        };
        let samples = [point("low", 0.0), point("high", 10.0)];
        let upper = empirical(
            "reject_a_above",
            "null",
            0.1,
            CompositeNull::WorstCase,
            &samples,
            0.95,
        );
        let lower = empirical(
            "reject_b_below",
            "null",
            0.1,
            CompositeNull::WorstCase,
            &samples,
            0.95,
        );
        // Upper tail: the larger quantile (point `high`); lower tail: the smaller (`low`).
        assert!((upper.value.unwrap() - (90.1 + 10.0)).abs() < 1e-9);
        assert!((lower.value.unwrap() - 10.9).abs() < 1e-9);
        assert!(upper.note.unwrap().contains("`high`"));
        assert!(lower.note.unwrap().contains("`low`"));
        // Pooled by weight, the quantile lies between the two points'.
        let pooled = empirical(
            "reject_a_above",
            "null",
            0.1,
            CompositeNull::Weighted,
            &samples,
            0.95,
        );
        let value = pooled.value.unwrap();
        assert!(90.0 < value && value < 100.1, "{value}");
        assert!(pooled.lower.is_none());
    }
}
