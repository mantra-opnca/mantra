//! The comparison every check of one number per unit makes (issue #486): where each unit's
//! observed number falls among its own simulations, and where the observed population statistic
//! falls among the replicates' statistics. `nca.rs` reads it on dose profiles, `derived.rs` on
//! subjects; each reduces its own records first, by its own visits, limits and follow-up, and
//! hands over one [`Reading`] a unit a side.
//!
//! A reading is placed by its [`UnitKey`], never by its row: a key the check does not expect, one
//! given twice and one never given are each refused by name. A statistic is formed within each
//! replicate and then summarized over the replicates, so units are never pooled across them.

use mantra_types::math;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A statistic over the units of one side.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Statistic {
    Quantile {
        /// In (0, 1).
        probability: f64,
    },
    Mean,
    /// Defined where every value is positive.
    GeometricMean,
}

impl Statistic {
    pub fn label(&self) -> String {
        match self {
            Self::Quantile { probability } => format!("p{}", probability * 100.0),
            Self::Mean => "mean".into(),
            Self::GeometricMean => "geometric mean".into(),
        }
    }
}

/// What one number belongs to. A subject's repeated doses are units of their own, told apart by
/// `profile`; a number of the subject as a whole has none.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnitKey {
    pub stratum: String,
    pub metric: String,
    pub subject: String,
    pub profile: Option<String>,
}

impl std::fmt::Display for UnitKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}` of subject {}", self.metric, self.subject)?;
        if let Some(profile) = &self.profile {
            write!(f, ", profile {profile}")?;
        }
        write!(f, " (stratum {})", self.stratum)
    }
}

/// A unit's number on one side, or why it has none.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub value: Option<f64>,
    /// Why there is no value; read only where there is none.
    pub reason: String,
}

/// How the readings are compared.
pub struct ComparisonRules<'a> {
    pub statistics: &'a [Statistic],
    pub quantile_type: QuantileType,
    /// The level of the interval over replicates.
    pub interval: f64,
    /// Fewer units with a value leave a side's statistic undefined.
    pub minimum: usize,
    /// What a unit is called in a reason (`profiles`, `subjects`).
    pub units: &'a str,
    /// Why the metric's statistic is not formed at all, where it is not.
    pub refused: &'a dyn Fn(&Statistic) -> Option<String>,
}

/// The replicates' median and interval, and the observed number's place among them.
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    pub defined: usize,
    /// Defined replicates equal to the observed number.
    pub tied: usize,
    pub median: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    /// The share of the defined replicates below the observed number, ties counting half.
    pub percentile: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatisticComparison {
    pub statistic: Statistic,
    pub observed: Result<f64, String>,
    /// In replicate order.
    pub replicates: Vec<Result<f64, String>>,
    pub placed: Placed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnitComparison {
    pub key: UnitKey,
    pub observed: Reading,
    pub placed: Placed,
}

/// One group of units compared.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub observed_defined: usize,
    /// Units without an observed value, by reason.
    pub observed_undefined: BTreeMap<String, usize>,
    /// Unit-replicates without a value, by reason.
    pub simulated_undefined: BTreeMap<String, usize>,
    /// The fewest and most units with a value in a replicate.
    pub simulated_defined_range: [usize; 2],
    pub statistics: Vec<StatisticComparison>,
    /// In the order the members were declared.
    pub units: Vec<UnitComparison>,
}

/// The readings of one group of units: its members declared first, each then given its observed
/// reading and one a replicate, in any order.
pub struct KeyedReadings {
    members: Vec<UnitKey>,
    index: BTreeMap<UnitKey, usize>,
    observed: Vec<Option<Reading>>,
    /// By replicate, then member.
    simulated: Vec<Vec<Option<Reading>>>,
}

impl KeyedReadings {
    pub fn new(members: Vec<UnitKey>, replicates: usize) -> Result<Self, String> {
        let mut index = BTreeMap::new();
        for (i, key) in members.iter().enumerate() {
            if index.insert(key.clone(), i).is_some() {
                return Err(format!("{key} is a unit of the comparison twice"));
            }
        }
        let n = members.len();
        Ok(Self {
            members,
            index,
            observed: vec![None; n],
            simulated: vec![vec![None; n]; replicates],
        })
    }

    fn at(&self, key: &UnitKey) -> Result<usize, String> {
        self.index
            .get(key)
            .copied()
            .ok_or_else(|| format!("{key} is not a unit of the comparison"))
    }

    pub fn observe(&mut self, key: &UnitKey, reading: Reading) -> Result<(), String> {
        let i = self.at(key)?;
        if self.observed[i].replace(reading).is_some() {
            return Err(format!("{key} has two observed values"));
        }
        Ok(())
    }

    pub fn simulate(
        &mut self,
        replicate: usize,
        key: &UnitKey,
        reading: Reading,
    ) -> Result<(), String> {
        let i = self.at(key)?;
        let of_replicate = self
            .simulated
            .get_mut(replicate)
            .ok_or_else(|| format!("{key}: replicate {replicate} is not one of the check's"))?;
        if of_replicate[i].replace(reading).is_some() {
            return Err(format!("{key} has two values in replicate {replicate}"));
        }
        Ok(())
    }

    pub fn compare(self, rules: &ComparisonRules) -> Result<Comparison, String> {
        let Self {
            members,
            observed,
            simulated,
            ..
        } = self;
        let complete = |side: Vec<Option<Reading>>,
                        which: &dyn Fn() -> String|
         -> Result<Vec<Reading>, String> {
            side.into_iter()
                .zip(&members)
                .map(|(r, key)| r.ok_or_else(|| format!("{key} has no reading {}", which())))
                .collect()
        };
        let observed = complete(observed, &|| "on the observed side".into())?;
        let simulated = simulated
            .into_iter()
            .enumerate()
            .map(|(r, side)| complete(side, &|| format!("in replicate {r}")))
            .collect::<Result<Vec<_>, String>>()?;
        let mut observed_undefined = BTreeMap::new();
        let observed_values = values_of(&observed, &mut observed_undefined);
        let mut simulated_undefined = BTreeMap::new();
        let per_replicate: Vec<Vec<f64>> = simulated
            .iter()
            .map(|side| values_of(side, &mut simulated_undefined))
            .collect();
        let counts = || per_replicate.iter().map(Vec::len);
        let statistics = rules
            .statistics
            .iter()
            .map(|s| {
                let refused = (rules.refused)(s);
                let form = |values: &[f64]| match &refused {
                    Some(why) => Err(why.clone()),
                    None => statistic(values, s, rules.quantile_type, rules.minimum, rules.units),
                };
                let observed = form(&observed_values);
                let replicates: Vec<Result<f64, String>> =
                    per_replicate.iter().map(|v| form(v)).collect();
                let defined: Vec<f64> = replicates.iter().flatten().copied().collect();
                StatisticComparison {
                    statistic: *s,
                    placed: placed(observed.as_ref().ok().copied(), &defined, rules),
                    observed,
                    replicates,
                }
            })
            .collect();
        let units = members
            .into_iter()
            .zip(observed)
            .enumerate()
            .map(|(i, (key, observed))| {
                let defined: Vec<f64> = simulated.iter().filter_map(|side| side[i].value).collect();
                UnitComparison {
                    key,
                    placed: placed(observed.value, &defined, rules),
                    observed,
                }
            })
            .collect();
        Ok(Comparison {
            observed_defined: observed_values.len(),
            observed_undefined,
            simulated_undefined,
            simulated_defined_range: [counts().min().unwrap_or(0), counts().max().unwrap_or(0)],
            statistics,
            units,
        })
    }
}

/// One side's values in member order, the readings without one counted by reason.
fn values_of(side: &[Reading], undefined: &mut BTreeMap<String, usize>) -> Vec<f64> {
    side.iter()
        .filter_map(|r| {
            if r.value.is_none() {
                *undefined.entry(r.reason.clone()).or_insert(0) += 1;
            }
            r.value
        })
        .collect()
}

fn placed(observed: Option<f64>, defined: &[f64], rules: &ComparisonRules) -> Placed {
    let mut sorted = defined.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
    let lower = (1.0 - rules.interval) / 2.0;
    let at = |p: f64| quantile_sorted(&sorted, p, rules.quantile_type);
    Placed {
        defined: defined.len(),
        tied: observed.map_or(0, |o| defined.iter().filter(|v| **v == o).count()),
        median: at(0.5),
        lower: at(lower),
        upper: at(1.0 - lower),
        percentile: observed.and_then(|o| percentile_of(o, defined)),
    }
}

/// A statistic of one side's values, or why it is undefined; `units` names what is counted.
pub fn statistic(
    values: &[f64],
    statistic: &Statistic,
    quantile_type: QuantileType,
    minimum: usize,
    units: &str,
) -> Result<f64, String> {
    if values.len() < minimum {
        return Err(format!(
            "{} estimable {units}, fewer than {minimum}",
            values.len()
        ));
    }
    if values.is_empty() {
        return Err("no values".into());
    }
    let n = values.len() as f64;
    match statistic {
        Statistic::Quantile { probability } => {
            let mut v = values.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
            quantile_sorted(&v, *probability, quantile_type).ok_or_else(|| "no values".into())
        }
        Statistic::Mean => Ok(values.iter().sum::<f64>() / n),
        Statistic::GeometricMean => {
            if values.iter().any(|v| *v <= 0.0) {
                return Err("a value not positive".into());
            }
            Ok(math::exp(
                values.iter().map(|v| math::ln(*v)).sum::<f64>() / n,
            ))
        }
    }
}

/// The observed number's place among the replicates': the fraction below, ties counting half.
pub fn percentile_of(observed: f64, replicates: &[f64]) -> Option<f64> {
    if replicates.is_empty() {
        return None;
    }
    let below = replicates.iter().filter(|v| **v < observed).count() as f64;
    let ties = replicates.iter().filter(|v| **v == observed).count() as f64;
    Some((below + 0.5 * ties) / replicates.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(subject: &str) -> UnitKey {
        UnitKey {
            stratum: "all".into(),
            metric: "cmax".into(),
            subject: subject.into(),
            profile: None,
        }
    }

    fn value(v: f64) -> Reading {
        Reading {
            value: Some(v),
            reason: "ok".into(),
        }
    }

    fn rules(statistics: &[Statistic]) -> ComparisonRules<'_> {
        ComparisonRules {
            statistics,
            quantile_type: QuantileType::Type7,
            interval: 0.9,
            minimum: 1,
            units: "subjects",
            refused: &|_| None,
        }
    }

    #[test]
    fn a_reading_is_placed_by_its_key_and_every_misfit_is_named() {
        let members = || vec![key("a"), key("b")];
        assert!(KeyedReadings::new(vec![key("a"), key("a")], 1)
            .err()
            .unwrap()
            .contains("twice"));
        let mut r = KeyedReadings::new(members(), 1).unwrap();
        r.observe(&key("b"), value(2.0)).unwrap();
        assert!(r
            .observe(&key("b"), value(2.0))
            .unwrap_err()
            .contains("two observed"));
        assert!(r
            .observe(&key("c"), value(2.0))
            .unwrap_err()
            .contains("not a unit"));
        assert!(r
            .simulate(1, &key("a"), value(1.0))
            .unwrap_err()
            .contains("replicate 1"));
        r.observe(&key("a"), value(1.0)).unwrap();
        // A second dose of a subject is another unit, never the subject's own.
        let second = UnitKey {
            profile: Some("a#2".into()),
            ..key("a")
        };
        assert!(r.simulate(0, &second, value(9.0)).is_err());
        r.simulate(0, &key("b"), value(5.0)).unwrap();
        let missing = r.compare(&rules(&[Statistic::Mean])).unwrap_err();
        assert!(
            missing.contains("subject a") && missing.contains("replicate 0"),
            "{missing}"
        );
        // The order the readings come in changes nothing.
        let run = |order: [&str; 2]| {
            let mut r = KeyedReadings::new(members(), 1).unwrap();
            for s in order {
                let v = if s == "a" { 1.0 } else { 2.0 };
                r.observe(&key(s), value(v)).unwrap();
                r.simulate(0, &key(s), value(10.0 * v)).unwrap();
            }
            r.compare(&rules(&[Statistic::Mean])).unwrap()
        };
        assert_eq!(run(["a", "b"]), run(["b", "a"]));
        assert_eq!(run(["b", "a"]).units[0].placed.median, Some(10.0));
    }

    /// Three subjects in two replicates that differ by a shift: each replicate's median is 2 and
    /// 12, whose median is 7; the six values pooled have the median 6.5.
    #[test]
    fn a_statistic_is_formed_within_each_replicate_and_never_over_the_pool() {
        let ids = ["a", "b", "c"];
        let mut r = KeyedReadings::new(ids.iter().map(|s| key(s)).collect(), 2).unwrap();
        for (i, s) in ids.iter().enumerate() {
            r.observe(&key(s), value(2.0)).unwrap();
            r.simulate(0, &key(s), value([1.0, 2.0, 3.0][i])).unwrap();
            r.simulate(1, &key(s), value([10.0, 12.0, 14.0][i]))
                .unwrap();
        }
        let median = [Statistic::Quantile { probability: 0.5 }];
        let c = r.compare(&rules(&median)).unwrap();
        assert_eq!(c.statistics[0].replicates, vec![Ok(2.0), Ok(12.0)]);
        assert_eq!(c.statistics[0].placed.median, Some(7.0));
        // Below one replicate and tied with the other.
        assert_eq!(c.statistics[0].placed.percentile, Some(0.25));
        assert_eq!(c.statistics[0].placed.tied, 1);
    }

    #[test]
    fn statistics_keep_their_denominators() {
        let of = |v: &[f64], s: Statistic, minimum| {
            statistic(v, &s, QuantileType::Type7, minimum, "profiles")
        };
        assert_eq!(
            of(&[1.0, 2.0], Statistic::Mean, 3),
            Err("2 estimable profiles, fewer than 3".into())
        );
        assert!(of(&[1.0, -1.0], Statistic::GeometricMean, 1).is_err());
        let g = of(&[1.0, 4.0], Statistic::GeometricMean, 1).unwrap();
        assert!((g - 2.0).abs() < 1e-15);
        assert_eq!(of(&[], Statistic::Mean, 0), Err("no values".into()));
        assert_eq!(percentile_of(2.0, &[1.0, 2.0, 3.0, 4.0]), Some(0.375));
        assert_eq!(percentile_of(2.0, &[]), None);
    }
}
