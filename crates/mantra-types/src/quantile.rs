//! Sample quantiles under a declared definition (Hyndman & Fan 1996, types 1 to 9), the one
//! implementation the plot statistics and the predictive checks (issue #87) read. A quantile is
//! never "the" quantile: every caller records the type it used.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Hyndman and Fan's sample quantile definitions. `Type7` is R's and NumPy's default (linear
/// interpolation between order statistics at `(n - 1) p`); `Type6` is the Weibull plotting
/// position `p (n + 1)`; `Type2` averages at discontinuities; `Type1` is the inverse of the
/// empirical distribution function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QuantileType {
    Type1,
    Type2,
    Type3,
    Type4,
    Type5,
    Type6,
    Type7,
    Type8,
    Type9,
}

impl QuantileType {
    pub fn number(self) -> u8 {
        match self {
            Self::Type1 => 1,
            Self::Type2 => 2,
            Self::Type3 => 3,
            Self::Type4 => 4,
            Self::Type5 => 5,
            Self::Type6 => 6,
            Self::Type7 => 7,
            Self::Type8 => 8,
            Self::Type9 => 9,
        }
    }

    /// Hyndman & Fan's continuous types (4 to 9) as `(alpha, beta)`: the sample point of
    /// probability `p` is at the 1-based position `p (n + 1 - alpha - beta) + alpha`.
    fn plotting_position(self) -> Option<(f64, f64)> {
        match self {
            Self::Type4 => Some((0.0, 1.0)),
            Self::Type5 => Some((0.5, 0.5)),
            Self::Type6 => Some((0.0, 0.0)),
            Self::Type7 => Some((1.0, 1.0)),
            Self::Type8 => Some((1.0 / 3.0, 1.0 / 3.0)),
            Self::Type9 => Some((3.0 / 8.0, 3.0 / 8.0)),
            _ => None,
        }
    }
}

/// The `p` quantile of `sorted` (ascending, finite) under `kind`; `None` for an empty sample or
/// a `p` outside [0, 1].
pub fn quantile_sorted(sorted: &[f64], p: f64, kind: QuantileType) -> Option<f64> {
    let n = sorted.len();
    if n == 0 || !(0.0..=1.0).contains(&p) || !p.is_finite() {
        return None;
    }
    let at = |k: usize| sorted[k.clamp(1, n) - 1];
    let nf = n as f64;
    match kind {
        QuantileType::Type1 | QuantileType::Type2 | QuantileType::Type3 => {
            let np = nf * p;
            // Type 3 is the nearest even order statistic (SAS definition 2): shifted by a half.
            let j_plus = match kind {
                QuantileType::Type3 => np - 0.5,
                _ => np,
            };
            let j = j_plus.floor();
            let g = j_plus - j;
            let j = j as i64;
            let low = at(j.max(0) as usize);
            let high = at((j + 1).max(0) as usize);
            let value = match kind {
                QuantileType::Type1 => {
                    if g > 0.0 {
                        high
                    } else {
                        low
                    }
                }
                QuantileType::Type2 => {
                    if g > 0.0 {
                        high
                    } else {
                        0.5 * (low + high)
                    }
                }
                _ => {
                    if g == 0.0 && j % 2 == 0 {
                        low
                    } else {
                        high
                    }
                }
            };
            Some(value)
        }
        _ => {
            let (alpha, beta) = kind.plotting_position().expect("a continuous type");
            let h = p * (nf + 1.0 - alpha - beta) + alpha;
            let h = h.clamp(1.0, nf);
            let j = h.floor();
            let g = h - j;
            let j = j as usize;
            let low = at(j);
            let high = at(j + 1);
            // On an order statistic the quantile is that value, whatever its neighbour is: a
            // censored neighbour (an infinity) would otherwise make `0 * inf` of it.
            if g == 0.0 {
                return Some(low);
            }
            Some(low + g * (high - low))
        }
    }
}

/// The `p` quantile of the finite values of `values` under `kind`, and how many were not finite.
pub fn quantile(values: &[f64], p: f64, kind: QuantileType) -> (Option<f64>, usize) {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let dropped = values.len() - sorted.len();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    (quantile_sorted(&sorted, p, kind), dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quantile_on_an_order_statistic_is_that_value_beside_an_infinite_neighbour() {
        // Type 7 of five values at p = 0.25 is the second order statistic exactly.
        let sorted = [f64::NEG_INFINITY, 1.0, 2.0, 3.0, f64::INFINITY];
        assert_eq!(
            quantile_sorted(&sorted, 0.25, QuantileType::Type7),
            Some(1.0)
        );
        assert_eq!(
            quantile_sorted(&sorted, 0.75, QuantileType::Type7),
            Some(3.0)
        );
        // Between a finite value and an infinite one it is not finite.
        let between = quantile_sorted(&sorted, 0.1, QuantileType::Type7).unwrap();
        assert!(!between.is_finite());
    }

    /// R 4.x: `quantile(c(1, 2, 4, 7, 11, 16), c(0.1, 0.25, 0.5, 0.9), type = k)`, as R printed it.
    #[test]
    fn every_type_matches_r_on_a_small_sample() {
        let x = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0];
        let expected: [(QuantileType, [f64; 4]); 9] = [
            (QuantileType::Type1, [1.0, 2.0, 4.0, 16.0]),
            (QuantileType::Type2, [1.0, 2.0, 5.5, 16.0]),
            (QuantileType::Type3, [1.0, 2.0, 4.0, 11.0]),
            (QuantileType::Type4, [1.0, 1.5, 4.0, 13.0]),
            (QuantileType::Type5, [1.1, 2.0, 5.5, 15.5]),
            (QuantileType::Type6, [1.0, 1.75, 5.5, 16.0]),
            (QuantileType::Type7, [1.5, 2.5, 5.5, 13.5]),
            (QuantileType::Type8, [1.0, 1.916_666_666_666_667, 5.5, 16.0]),
            (QuantileType::Type9, [1.0, 1.9375, 5.5, 16.0]),
        ];
        for (kind, values) in expected {
            for (p, want) in [0.1, 0.25, 0.5, 0.9].into_iter().zip(values) {
                let got = quantile_sorted(&x, p, kind).unwrap();
                assert!(
                    (got - want).abs() < 1e-12,
                    "{kind:?} p={p}: {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn non_finite_values_are_counted_and_an_empty_sample_has_no_quantile() {
        let (q, dropped) = quantile(
            &[3.0, f64::NAN, 1.0, f64::INFINITY, 2.0],
            0.5,
            QuantileType::Type7,
        );
        assert_eq!((q, dropped), (Some(2.0), 2));
        assert_eq!(quantile(&[], 0.5, QuantileType::Type7), (None, 0));
        assert_eq!(quantile_sorted(&[1.0], 1.5, QuantileType::Type7), None);
    }
}
