//! Expected information of one unit's *reported* records under lower limits of quantification, by
//! quadrature (issue #51).
//!
//! A record with a limit is reported as its value at or above it and as the event below it
//! otherwise, so the law of what is reported is a mixture over the `2^n` patterns of `n` records:
//!
//! ```text
//! E[s s^T] = sum over patterns of  int p(r) s(r) s(r)^T dy_above,   s(r) = d ln p(r)
//! ```
//!
//! with `ln p(r) = ln int p(x) prod_j p(r_j | x) dx` the exact marginal of the joint reported
//! history ([`crate::marginal_information`]). Production simulates and scores a Laplace closure;
//! this enumerates and integrates, so the two share the density's definition alone.

use crate::frem_geometry::Jet2;
use crate::marginal_information::reference_quadrature_marginal;
use mantra_types::math;

type Matrix = Vec<Vec<f64>>;

/// Five-point Gauss-Legendre on `[-1, 1]`.
const NODES: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189_08),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.906_179_845_938_664, 0.236_926_885_056_189_08),
];

/// Where one record's reported values lie.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReportedRecord {
    /// The limit; absent, every value is reported.
    pub limit: Option<f64>,
    /// The interval that holds all but a negligible part of the value's law.
    pub support: (f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceReportedInformation {
    /// `E[s s^T]`.
    pub information: Matrix,
    /// `E[s]`, zero but for the quadrature's error.
    pub mean_score: Vec<f64>,
    /// The mass the rule found, one but for its error.
    pub probability: f64,
    /// Each record's probability of being reported as below its limit.
    pub below: Vec<f64>,
}

/// The information of `records` under `density(x, r) = ln p(x) + sum_j ln p(r_j | x)`, `r_j` the
/// value or `None` for the event below the limit, over a latent vector of length `q`. `panels`
/// five-point panels cover each record's reported values and `nodes` Gauss-Hermite points each
/// latent coordinate. `None` where a marginal has no value.
pub fn reference_reported_information<F>(
    density: &F,
    q: usize,
    records: &[ReportedRecord],
    panels: usize,
    nodes: usize,
) -> Option<ReferenceReportedInformation>
where
    F: Fn(&[f64], &[Option<f64>]) -> Jet2,
{
    // Each record's outcomes: the event below its limit, then the values above it.
    let outcomes: Vec<Vec<(Option<f64>, f64)>> = records
        .iter()
        .map(|record| {
            let (lower, upper) = record.support;
            let from = record.limit.map_or(lower, |limit| limit.max(lower));
            let half = 0.5 * (upper - from) / panels as f64;
            let mut of = Vec::new();
            if record.limit.is_some() {
                of.push((None, 1.0));
            }
            for panel in 0..panels {
                let centre = from + (2 * panel + 1) as f64 * half;
                of.extend(NODES.map(|(x, w)| (Some(centre + half * x), half * w)));
            }
            of
        })
        .collect();
    let mut out: Option<ReferenceReportedInformation> = None;
    for index in 0..outcomes.iter().map(Vec::len).product() {
        let mut rest = index;
        let mut weight = 1.0;
        let mut reported = Vec::with_capacity(records.len());
        for of in &outcomes {
            let (value, w) = of[rest % of.len()];
            rest /= of.len();
            weight *= w;
            reported.push(value);
        }
        let marginal = reference_quadrature_marginal(&|x: &[f64]| density(x, &reported), q, nodes)?;
        let mass = weight * math::exp(marginal.loglik);
        let m = marginal.score.len();
        let sum = out.get_or_insert_with(|| ReferenceReportedInformation {
            information: vec![vec![0.0; m]; m],
            mean_score: vec![0.0; m],
            probability: 0.0,
            below: vec![0.0; records.len()],
        });
        sum.probability += mass;
        for (below, value) in sum.below.iter_mut().zip(&reported) {
            if value.is_none() {
                *below += mass;
            }
        }
        for a in 0..m {
            sum.mean_score[a] += mass * marginal.score[a];
            for b in 0..m {
                sum.information[a][b] += mass * marginal.score[a] * marginal.score[b];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::likelihood::{reference_normal_cdf, reference_standard_normal_pdf};
    use crate::marginal_information::jet_left_censored_normal_loglik;

    /// `x ~ N(0, 1)`, `y_j ~ N(mu + omega x, sigma^2)`, over `[mu; ln sigma]` with `omega` held.
    fn density(omega: f64, limit: f64) -> impl Fn(&[f64], &[Option<f64>]) -> Jet2 {
        move |x, reported| {
            let mean = Jet2::variable(2, 0, 1.0).add_constant(omega * x[0]);
            let log_sd = Jet2::variable(2, 1, 0.0);
            let half_log_two_pi = 0.5 * math::ln(2.0 * std::f64::consts::PI);
            let mut total = Jet2::constant(2, -0.5 * x[0] * x[0] - half_log_two_pi);
            for value in reported {
                total = total.add(&match value {
                    Some(y) => {
                        let z = mean.neg().add_constant(*y).div(&log_sd.exp());
                        z.mul(&z)
                            .scale(-0.5)
                            .sub(&log_sd)
                            .add_constant(-half_log_two_pi)
                    }
                    None => jet_left_censored_normal_loglik(limit, &mean, &log_sd.exp()),
                });
            }
            total
        }
    }

    /// A scalar Gaussian's information about its mean has a closed form under a limit:
    /// `(1 - Phi(z)) + z phi(z) + phi(z)^2 / Phi(z)` over the variance.
    #[test]
    fn a_scalar_gaussian_has_its_closed_form_and_tends_to_the_uncensored_one() {
        for limit in [-6.0, -1.0, 0.5, 1.0, 2.0] {
            let found = reference_reported_information(
                &density(0.0, limit),
                1,
                &[ReportedRecord {
                    limit: Some(limit),
                    support: (-9.0, 11.0),
                }],
                40,
                4,
            )
            .unwrap();
            let z = limit - 1.0;
            let (tail, at) = (reference_normal_cdf(z), reference_standard_normal_pdf(z));
            let exact = 1.0 - tail + z * at + at * at / tail;
            assert!(
                (found.information[0][0] - exact).abs() < 1e-7,
                "limit {limit}: {} vs {exact}",
                found.information[0][0]
            );
            assert!((found.probability - 1.0).abs() < 1e-9);
            assert!((found.below[0] - tail).abs() < 1e-9);
            assert!(found.mean_score.iter().all(|s| s.abs() < 1e-7));
            if limit == -6.0 {
                assert!((found.information[0][0] - 1.0).abs() < 1e-7);
                assert!((found.information[1][1] - 2.0).abs() < 1e-6);
            }
        }
    }

    /// Two records that share an effect: with every value reported the information about the mean
    /// is `2 / (sigma^2 + 2 omega^2)`, and the sum of the records' own is far from the joint one.
    #[test]
    fn records_that_share_an_effect_are_not_added() {
        let record = |limit| ReportedRecord {
            limit,
            support: (-13.0, 15.0),
        };
        let of = |records: &[ReportedRecord]| {
            reference_reported_information(&density(1.5, 1.0), 1, records, 9, 20)
                .unwrap()
                .information[0][0]
        };
        assert!((of(&[record(None), record(None)]) - 2.0 / 5.5).abs() < 1e-4);
        let joint = of(&[record(Some(1.0)), record(Some(1.0))]);
        let added = 2.0 * of(&[record(Some(1.0))]);
        assert!(joint < 2.0 / 5.5 && added > 1.4 * joint, "{added} {joint}");
    }
}
