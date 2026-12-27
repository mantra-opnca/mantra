//! Statistical transforms (issue #87, slice 2): each takes values and a declared request and
//! returns the summary as a table, with the [`StatRecord`] that says how it was computed. A
//! renderer draws the table; it never computes one of these. Non-finite values are counted,
//! never silently dropped, and every request's parameters are recorded on the layer.

use crate::{Column, DataTable, StatRecord};
use mantra_types::math;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

/// Why a statistic could not be formed, named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatError(pub String);

impl std::fmt::Display for StatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StatError {}

fn finite_sorted(values: &[f64]) -> (Vec<f64>, usize) {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let dropped = values.len() - sorted.len();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    (sorted, dropped)
}

fn record(
    transform: &str,
    algorithm: &str,
    parameters: BTreeMap<String, serde_json::Value>,
) -> StatRecord {
    StatRecord {
        transform: transform.to_string(),
        algorithm: Some(algorithm.to_string()),
        parameters,
        source_table: None,
    }
}

fn sd(sorted: &[f64]) -> f64 {
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    (sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
}

// ------------------------------------------------------------------------------------------
// Histogram
// ------------------------------------------------------------------------------------------

/// How the bins are chosen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum Bins {
    /// Declared edges, ascending.
    Edges { edges: Vec<f64> },
    /// `count` equal bins over the data's range.
    Count { count: usize },
    /// Sturges: `ceil(log2 n) + 1` equal bins.
    Sturges,
    /// Freedman–Diaconis: width `2 IQR n^(-1/3)` (type-7 quartiles).
    FreedmanDiaconis,
}

/// Which side of a bin is closed. The outermost edge is closed on both sides, so the minimum and
/// maximum are always counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Closed {
    /// `[a, b)`.
    Left,
    /// `(a, b]`.
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Normalization {
    Count,
    /// Count over the number of finite values.
    Proportion,
    /// Proportion over bin width: integrates to one.
    Density,
}

impl Normalization {
    pub fn name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Proportion => "proportion",
            Self::Density => "density",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistogramRequest {
    pub bins: Bins,
    pub closed: Closed,
    pub normalization: Normalization,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub edges: Vec<f64>,
    pub counts: Vec<usize>,
    pub heights: Vec<f64>,
    pub n: usize,
    pub non_finite: usize,
    /// Finite values outside declared edges.
    pub outside: usize,
}

pub fn histogram(values: &[f64], request: &HistogramRequest) -> Result<Histogram, StatError> {
    let (sorted, non_finite) = finite_sorted(values);
    let edges = match &request.bins {
        Bins::Edges { edges } => {
            if edges.len() < 2
                || edges
                    .windows(2)
                    .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
                || edges.iter().any(|e| !e.is_finite())
            {
                return Err(StatError(
                    "histogram edges must be at least two finite, strictly increasing values"
                        .into(),
                ));
            }
            edges.clone()
        }
        rule => {
            if sorted.is_empty() {
                return Err(StatError(
                    "a histogram of no finite values has no range to bin".into(),
                ));
            }
            let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
            let n = sorted.len() as f64;
            let count = match rule {
                Bins::Count { count } if *count == 0 => {
                    return Err(StatError("a histogram needs at least one bin".into()))
                }
                Bins::Count { count } => *count,
                Bins::Sturges => (math::log2(n).ceil() as usize) + 1,
                Bins::FreedmanDiaconis => {
                    let q1 = quantile_sorted(&sorted, 0.25, QuantileType::Type7).unwrap_or(lo);
                    let q3 = quantile_sorted(&sorted, 0.75, QuantileType::Type7).unwrap_or(hi);
                    let width = 2.0 * (q3 - q1) * math::powf(n, -1.0 / 3.0);
                    if width > 0.0 {
                        (((hi - lo) / width).ceil() as usize).max(1)
                    } else {
                        1
                    }
                }
                Bins::Edges { .. } => unreachable!(),
            };
            let (lo, hi) = if hi > lo {
                (lo, hi)
            } else {
                (lo - 0.5, hi + 0.5)
            };
            // The last edge is the maximum itself: the arithmetic can round below it.
            (0..count)
                .map(|i| lo + (hi - lo) * i as f64 / count as f64)
                .chain([hi])
                .collect()
        }
    };
    let bins = edges.len() - 1;
    let mut counts = vec![0usize; bins];
    let mut outside = 0usize;
    let (first, last) = (edges[0], edges[bins]);
    for &v in &sorted {
        if v < first || v > last {
            outside += 1;
            continue;
        }
        let index = match request.closed {
            Closed::Left => {
                if v == last {
                    bins - 1
                } else {
                    edges.partition_point(|e| *e <= v) - 1
                }
            }
            Closed::Right => {
                if v == first {
                    0
                } else {
                    edges.partition_point(|e| *e < v) - 1
                }
            }
        };
        counts[index] += 1;
    }
    let n = sorted.len();
    let heights = counts
        .iter()
        .enumerate()
        .map(|(i, &c)| match request.normalization {
            Normalization::Count => c as f64,
            Normalization::Proportion => c as f64 / n.max(1) as f64,
            Normalization::Density => c as f64 / n.max(1) as f64 / (edges[i + 1] - edges[i]),
        })
        .collect();
    Ok(Histogram {
        edges,
        counts,
        heights,
        n,
        non_finite,
        outside,
    })
}

impl Histogram {
    /// One row per bin: `xmin`, `xmax`, `ymin` (0), `ymax` (its height), `count`.
    pub fn table(&self, id: &str) -> DataTable {
        let bins = self.counts.len();
        DataTable::new(id)
            .with(Column::finite("xmin", self.edges[..bins].iter().copied()))
            .with(Column::finite("xmax", self.edges[1..].iter().copied()))
            .with(Column::finite("ymin", vec![0.0; bins]))
            .with(Column::finite("ymax", self.heights.iter().copied()))
            .with(Column::finite(
                "count",
                self.counts.iter().map(|c| *c as f64),
            ))
    }

    pub fn stat(&self, request: &HistogramRequest) -> StatRecord {
        let mut p = BTreeMap::new();
        p.insert(
            "bins".into(),
            serde_json::to_value(&request.bins).expect("bins serialize"),
        );
        p.insert("edges".into(), json!(self.edges));
        p.insert(
            "closed".into(),
            serde_json::to_value(request.closed).expect("serializes"),
        );
        p.insert("normalization".into(), json!(request.normalization.name()));
        p.insert("n".into(), json!(self.n));
        p.insert("non_finite".into(), json!(self.non_finite));
        p.insert("outside_edges".into(), json!(self.outside));
        let algorithm = match request.bins {
            Bins::Edges { .. } => "declared edges",
            Bins::Count { .. } => "equal bins over the range",
            Bins::Sturges => "Sturges",
            Bins::FreedmanDiaconis => "Freedman-Diaconis",
        };
        record("histogram", algorithm, p)
    }
}

// ------------------------------------------------------------------------------------------
// Kernel density
// ------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    Gaussian,
    Epanechnikov,
}

/// The bandwidth: a rule (R's `bw.nrd0` is Silverman's, `bw.nrd` Scott's) or a declared value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum Bandwidth {
    /// `0.9 min(sd, IQR / 1.34) n^(-1/5)`.
    Silverman,
    /// `1.06 min(sd, IQR / 1.34) n^(-1/5)`.
    Scott,
    Fixed {
        value: f64,
    },
}

/// What happens at a bound the variable cannot cross (a concentration at zero).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Boundary {
    /// No bound: the density spills past the data.
    None,
    /// Reflection about the declared bounds; the grid stops at them.
    Reflect {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        upper: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DensityRequest {
    pub kernel: Kernel,
    pub bandwidth: Bandwidth,
    pub boundary: Boundary,
    /// `density` integrates to one; `count` to the sample size.
    pub normalization: Normalization,
    /// Grid points.
    pub points: usize,
    /// The grid extends this many bandwidths past the data (unless a bound stops it).
    pub cut: f64,
}

impl Default for DensityRequest {
    fn default() -> Self {
        Self {
            kernel: Kernel::Gaussian,
            bandwidth: Bandwidth::Silverman,
            boundary: Boundary::None,
            normalization: Normalization::Density,
            points: 256,
            cut: 3.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Density {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub bandwidth: f64,
    pub n: usize,
    pub non_finite: usize,
}

/// The standard normal density at `z`: the Gaussian kernel, and every normal curve a builder
/// draws (`N(mean, sd)` at `x` is this at `(x - mean) / sd`, over `sd`).
pub fn standard_normal_density(z: f64) -> f64 {
    math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt()
}

fn kernel_value(kernel: Kernel, u: f64) -> f64 {
    match kernel {
        Kernel::Gaussian => standard_normal_density(u),
        Kernel::Epanechnikov => {
            if u.abs() <= 1.0 {
                0.75 * (1.0 - u * u)
            } else {
                0.0
            }
        }
    }
}

pub fn density(values: &[f64], request: &DensityRequest) -> Result<Density, StatError> {
    let (sorted, non_finite) = finite_sorted(values);
    let n = sorted.len();
    if n < 2 {
        return Err(StatError(format!(
            "a density needs at least two finite values ({n} given)"
        )));
    }
    if request.points < 2 {
        return Err(StatError("a density needs at least two grid points".into()));
    }
    let bandwidth = match request.bandwidth {
        Bandwidth::Fixed { value } => value,
        rule => {
            let q1 = quantile_sorted(&sorted, 0.25, QuantileType::Type7).expect("non-empty");
            let q3 = quantile_sorted(&sorted, 0.75, QuantileType::Type7).expect("non-empty");
            let spread = {
                let s = sd(&sorted);
                let iqr = (q3 - q1) / 1.34;
                if iqr > 0.0 {
                    s.min(iqr)
                } else {
                    s
                }
            };
            let factor = if rule == Bandwidth::Silverman {
                0.9
            } else {
                1.06
            };
            factor * spread * math::powf(n as f64, -0.2)
        }
    };
    if !(bandwidth.is_finite() && bandwidth > 0.0) {
        return Err(StatError(format!(
            "the bandwidth is {bandwidth}: the values have no spread for a density"
        )));
    }
    let (mut lo, mut hi) = (
        sorted[0] - request.cut * bandwidth,
        sorted[n - 1] + request.cut * bandwidth,
    );
    let (lower, upper) = match request.boundary {
        Boundary::None => (None, None),
        Boundary::Reflect { lower, upper } => (lower, upper),
    };
    if let Some(l) = lower {
        if sorted[0] < l {
            return Err(StatError(format!(
                "a value {} is below the declared lower bound {l}",
                sorted[0]
            )));
        }
        lo = lo.max(l);
    }
    if let Some(u) = upper {
        if sorted[n - 1] > u {
            return Err(StatError(format!(
                "a value {} is above the declared upper bound {u}",
                sorted[n - 1]
            )));
        }
        hi = hi.min(u);
    }
    let scale = match request.normalization {
        Normalization::Count => n as f64,
        _ => 1.0,
    };
    let x: Vec<f64> = (0..request.points)
        .map(|i| lo + (hi - lo) * i as f64 / (request.points - 1) as f64)
        .collect();
    let y = x
        .iter()
        .map(|&t| {
            let mut total = 0.0;
            for &v in &sorted {
                total += kernel_value(request.kernel, (t - v) / bandwidth);
                if let Some(l) = lower {
                    total += kernel_value(request.kernel, (t - (2.0 * l - v)) / bandwidth);
                }
                if let Some(u) = upper {
                    total += kernel_value(request.kernel, (t - (2.0 * u - v)) / bandwidth);
                }
            }
            scale * total / (n as f64 * bandwidth)
        })
        .collect();
    Ok(Density {
        x,
        y,
        bandwidth,
        n,
        non_finite,
    })
}

impl Density {
    pub fn table(&self, id: &str) -> DataTable {
        DataTable::new(id)
            .with(Column::finite("x", self.x.iter().copied()))
            .with(Column::finite("y", self.y.iter().copied()))
    }

    pub fn stat(&self, request: &DensityRequest) -> StatRecord {
        let mut p = BTreeMap::new();
        p.insert(
            "kernel".into(),
            serde_json::to_value(request.kernel).expect("serializes"),
        );
        p.insert(
            "bandwidth_rule".into(),
            serde_json::to_value(request.bandwidth).expect("serializes"),
        );
        p.insert("bandwidth".into(), json!(self.bandwidth));
        p.insert(
            "boundary".into(),
            serde_json::to_value(request.boundary).expect("serializes"),
        );
        p.insert("normalization".into(), json!(request.normalization.name()));
        p.insert("points".into(), json!(request.points));
        p.insert("cut".into(), json!(request.cut));
        p.insert("n".into(), json!(self.n));
        p.insert("non_finite".into(), json!(self.non_finite));
        record("density", "kernel density estimate", p)
    }
}

// ------------------------------------------------------------------------------------------
// Empirical CDF
// ------------------------------------------------------------------------------------------

/// The empirical distribution function as steps: one row per distinct value, `y` the proportion
/// at or below it (drawn as a `step` with `hv`).
pub fn ecdf(values: &[f64]) -> Result<(DataTable, StatRecord), StatError> {
    let (sorted, non_finite) = finite_sorted(values);
    if sorted.is_empty() {
        return Err(StatError("an empirical CDF of no finite values".into()));
    }
    let n = sorted.len() as f64;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (i, v) in sorted.iter().enumerate() {
        if i + 1 < sorted.len() && sorted[i + 1] == *v {
            continue;
        }
        xs.push(*v);
        ys.push((i + 1) as f64 / n);
    }
    let mut p = BTreeMap::new();
    p.insert("n".into(), json!(sorted.len()));
    p.insert("non_finite".into(), json!(non_finite));
    Ok((
        DataTable::new("ecdf")
            .with(Column::finite("x", xs))
            .with(Column::finite("y", ys)),
        record("ecdf", "proportion at or below each distinct value", p),
    ))
}

// ------------------------------------------------------------------------------------------
// Box statistics
// ------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoxRequest {
    pub quantile: QuantileType,
    /// Whiskers reach the most extreme value within `coefficient` IQRs of the box (Tukey: 1.5).
    pub coefficient: f64,
}

impl Default for BoxRequest {
    fn default() -> Self {
        Self {
            quantile: QuantileType::Type7,
            coefficient: 1.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoxStats {
    pub lower_whisker: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub upper_whisker: f64,
    pub outliers: Vec<f64>,
    pub n: usize,
    pub non_finite: usize,
}

pub fn box_stats(values: &[f64], request: &BoxRequest) -> Result<BoxStats, StatError> {
    let (sorted, non_finite) = finite_sorted(values);
    if sorted.is_empty() {
        return Err(StatError("a box of no finite values".into()));
    }
    let q = |p| quantile_sorted(&sorted, p, request.quantile).expect("non-empty");
    let (q1, median, q3) = (q(0.25), q(0.5), q(0.75));
    let reach = request.coefficient * (q3 - q1);
    let inside: Vec<f64> = sorted
        .iter()
        .copied()
        .filter(|v| *v >= q1 - reach && *v <= q3 + reach)
        .collect();
    Ok(BoxStats {
        lower_whisker: inside.first().copied().unwrap_or(q1),
        q1,
        median,
        q3,
        upper_whisker: inside.last().copied().unwrap_or(q3),
        outliers: sorted
            .iter()
            .copied()
            .filter(|v| *v < q1 - reach || *v > q3 + reach)
            .collect(),
        n: sorted.len(),
        non_finite,
    })
}

impl BoxRequest {
    pub fn stat(&self) -> StatRecord {
        let mut p = BTreeMap::new();
        p.insert("quantile_type".into(), json!(self.quantile.number()));
        p.insert("whisker_coefficient".into(), json!(self.coefficient));
        record(
            "box",
            "Tukey box: quartiles, whiskers to the last value within the coefficient times the IQR",
            p,
        )
    }
}

// ------------------------------------------------------------------------------------------
// Normal QQ
// ------------------------------------------------------------------------------------------

/// Sorted sample against standard-normal quantiles at the plotting positions
/// `(i - a) / (n + 1 - 2a)`, `a = 3/8` for `n <= 10` and `1/2` above (R's `ppoints`).
pub fn normal_qq(values: &[f64]) -> Result<(DataTable, StatRecord), StatError> {
    let (sorted, non_finite) = finite_sorted(values);
    let n = sorted.len();
    if n == 0 {
        return Err(StatError("a QQ plot of no finite values".into()));
    }
    let a = if n <= 10 { 3.0 / 8.0 } else { 0.5 };
    let theoretical: Vec<f64> = (1..=n)
        .map(|i| {
            mantra_engine::diagnostics::standard_normal_quantile(
                (i as f64 - a) / (n as f64 + 1.0 - 2.0 * a),
            )
        })
        .collect();
    let mut p = BTreeMap::new();
    p.insert("plotting_position_a".into(), json!(a));
    p.insert("n".into(), json!(n));
    p.insert("non_finite".into(), json!(non_finite));
    Ok((
        DataTable::new("qq")
            .with(Column::finite("theoretical", theoretical))
            .with(Column::finite("sample", sorted)),
        record(
            "normal_qq",
            "sample order statistics against standard-normal quantiles",
            p,
        ),
    ))
}

// ------------------------------------------------------------------------------------------
// Jitter: a position adjustment, never a statistic
// ------------------------------------------------------------------------------------------

/// Offsets uniform on `[-width, width]`, one per row, from a ChaCha8 stream keyed by `seed`:
/// the same seed gives the same offsets on every machine. They move marks, not values.
pub fn jitter(rows: usize, width: f64, seed: u64) -> Vec<f64> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    (0..rows)
        .map(|_| width * (2.0 * rng.random::<f64>() - 1.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_histogram_counts_every_value_once_and_names_its_edges() {
        let values = [0.0, 0.5, 1.0, 1.0, 1.5, 2.0, f64::NAN];
        let request = HistogramRequest {
            bins: Bins::Edges {
                edges: vec![0.0, 1.0, 2.0],
            },
            closed: Closed::Left,
            normalization: Normalization::Count,
        };
        let h = histogram(&values, &request).unwrap();
        // [0, 1) holds 0 and 0.5; [1, 2] holds 1, 1, 1.5 and the closing 2.
        assert_eq!(h.counts, [2, 4]);
        assert_eq!(h.non_finite, 1);
        let right = histogram(
            &values,
            &HistogramRequest {
                closed: Closed::Right,
                ..request.clone()
            },
        )
        .unwrap();
        // [0, 1] holds 0, 0.5, 1, 1; (1, 2] holds 1.5 and 2.
        assert_eq!(right.counts, [4, 2]);
        let density = histogram(
            &values,
            &HistogramRequest {
                normalization: Normalization::Density,
                ..request.clone()
            },
        )
        .unwrap();
        let area: f64 = density
            .heights
            .iter()
            .zip(density.edges.windows(2))
            .map(|(h, w)| h * (w[1] - w[0]))
            .sum();
        assert!((area - 1.0).abs() < 1e-12);
        let stat = h.stat(&request);
        assert_eq!(stat.parameters["non_finite"], json!(1));
        assert!(histogram(
            &values,
            &HistogramRequest {
                bins: Bins::Edges {
                    edges: vec![1.0, 0.0]
                },
                ..request
            }
        )
        .is_err());
    }

    #[test]
    fn sturges_and_freedman_diaconis_choose_their_bin_counts() {
        let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let request = |bins| HistogramRequest {
            bins,
            closed: Closed::Left,
            normalization: Normalization::Count,
        };
        assert_eq!(
            histogram(&values, &request(Bins::Sturges))
                .unwrap()
                .counts
                .len(),
            8
        );
        // IQR 49.5, width 2 * 49.5 / 100^(1/3) = 21.33: ceil(99 / 21.33) = 5 bins.
        assert_eq!(
            histogram(&values, &request(Bins::FreedmanDiaconis))
                .unwrap()
                .counts
                .len(),
            5
        );
    }

    /// `lo + (hi - lo)` rounds below `hi` for some of these ranges, which dropped the maximum.
    #[test]
    fn a_rule_s_bins_hold_the_minimum_and_the_maximum_whatever_the_rounding() {
        let mut rounded_below = 0;
        for i in 1..200 {
            let (lo, hi) = (-1.7 - 0.013 * i as f64, 2.3 + 0.007 * i as f64);
            rounded_below += usize::from(lo + (hi - lo) < hi);
            let values = [lo, -0.4, 0.1, 0.2, 0.9, hi];
            for bins in [
                Bins::Count { count: 6 },
                Bins::Sturges,
                Bins::FreedmanDiaconis,
            ] {
                for closed in [Closed::Left, Closed::Right] {
                    let request = HistogramRequest {
                        bins: bins.clone(),
                        closed,
                        normalization: Normalization::Count,
                    };
                    let h = histogram(&values, &request).unwrap();
                    assert_eq!((h.outside, h.counts.iter().sum::<usize>()), (0, 6));
                    assert_eq!((h.edges[0], h.edges[h.edges.len() - 1]), (lo, hi));
                }
            }
        }
        assert!(rounded_below > 0, "no range here exercises the rounding");
    }

    #[test]
    fn a_gaussian_density_integrates_to_one_and_reflection_keeps_mass_inside_the_bound() {
        let values: Vec<f64> = (0..200)
            .map(|i| ((i as f64 + 0.5) / 200.0).powi(2) * 4.0)
            .collect();
        let request = DensityRequest {
            points: 2001,
            cut: 6.0,
            ..DensityRequest::default()
        };
        let d = density(&values, &request).unwrap();
        let step = d.x[1] - d.x[0];
        let area: f64 = d.y.iter().sum::<f64>() * step;
        assert!((area - 1.0).abs() < 1e-3, "{area}");
        let bounded = density(
            &values,
            &DensityRequest {
                boundary: Boundary::Reflect {
                    lower: Some(0.0),
                    upper: None,
                },
                ..request.clone()
            },
        )
        .unwrap();
        assert_eq!(bounded.x[0], 0.0);
        let area: f64 = bounded.y.iter().sum::<f64>() * (bounded.x[1] - bounded.x[0]);
        assert!((area - 1.0).abs() < 2e-3, "{area}");
        // Silverman's rule as R's bw.nrd0: 0.9 min(sd, IQR/1.34) n^-0.2.
        let (sorted, _) = finite_sorted(&values);
        let q1 = quantile_sorted(&sorted, 0.25, QuantileType::Type7).unwrap();
        let q3 = quantile_sorted(&sorted, 0.75, QuantileType::Type7).unwrap();
        let want = 0.9 * sd(&sorted).min((q3 - q1) / 1.34) * math::powf(200.0, -0.2);
        assert!((d.bandwidth - want).abs() < 1e-12);
        assert!(density(&[1.0, 1.0, 1.0], &request).is_err());
        assert!(density(
            &[-1.0, 2.0],
            &DensityRequest {
                boundary: Boundary::Reflect {
                    lower: Some(0.0),
                    upper: None
                },
                ..request
            }
        )
        .is_err());
    }

    #[test]
    fn the_ecdf_steps_at_each_distinct_value() {
        let (table, _) = ecdf(&[3.0, 1.0, 2.0, 2.0]).unwrap();
        let y = &table.column("y").unwrap().values;
        assert_eq!(
            (0..3).map(|r| y.number_at(r).unwrap()).collect::<Vec<_>>(),
            [0.25, 0.75, 1.0]
        );
    }

    #[test]
    fn a_box_reaches_the_last_value_within_its_whiskers_and_lists_the_rest() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0];
        let b = box_stats(&values, &BoxRequest::default()).unwrap();
        assert_eq!((b.q1, b.median, b.q3), (3.0, 5.0, 7.0));
        assert_eq!(b.upper_whisker, 8.0);
        assert_eq!(b.outliers, [100.0]);
    }

    #[test]
    fn qq_positions_follow_ppoints_and_jitter_is_reproducible() {
        let (table, stat) = normal_qq(&[0.3, -1.0, 2.0]).unwrap();
        assert_eq!(stat.parameters["plotting_position_a"], json!(0.375));
        let t = &table.column("theoretical").unwrap().values;
        // ppoints(3) = (1 - 3/8) / (3 + 1/4) = 0.1923...; qnorm of it is -0.8694...
        assert!((t.number_at(0).unwrap() + 0.869_423_7).abs() < 1e-6);
        assert_eq!(jitter(5, 0.2, 7), jitter(5, 0.2, 7));
        assert!(jitter(1000, 0.2, 7).iter().all(|o| o.abs() <= 0.2));
        assert_ne!(jitter(5, 0.2, 7), jitter(5, 0.2, 8));
    }
}
