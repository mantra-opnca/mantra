//! The Gaussian families a subject's variational posterior is taken from (issue #55).
//!
//! `q_i(w) = N(m_i, S_i)` on the latent vector `w` whose prior is `N(0, I)` (`eta = B(c) w`), and
//! its parameters are one flat vector, the mean first:
//!
//! - mean field: `S = diag(exp 2 l)`, `k` numbers. Independence is declared of `w`, which is
//!   independence of the random effects only where Omega is diagonal;
//! - low rank: `S = diag(exp 2 l) + U U'`, `k + k r` numbers, `U` by rows;
//! - structured: `S = C C'`, `C` lower triangular by rows with the logarithm of its diagonal.
//!
//! A draw is a fixed linear map of standard normal noise, `w = m + A(params) e`, so the gradient
//! of an expectation is the latent gradient pulled back through that map.

use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The declared covariance structure of every subject's Gaussian posterior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PosteriorFamily {
    MeanField,
    /// `diag(d^2) + U U'` with `rank` columns in `U`.
    LowRank {
        rank: usize,
    },
    /// A full covariance by its lower Cholesky factor.
    Structured,
}

/// The slot of row `i`, column `j <= i` in a lower triangle stored by rows.
fn lower(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

impl PosteriorFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::MeanField => "mean_field",
            Self::LowRank { .. } => "low_rank",
            Self::Structured => "structured",
        }
    }

    pub(crate) fn validate(self, k: usize) -> Result<()> {
        if let Self::LowRank { rank } = self {
            if rank == 0 || rank >= k {
                return Err(MantraError::Validation(format!(
                    "variational.family.rank must lie in 1..{k} for {k} latent coordinates, got \
                     {rank}; declare `mean_field` or `structured` instead"
                )));
            }
        }
        Ok(())
    }

    /// The units a joint quasi-Newton state reads this subject's block in, fixed at the posterior
    /// `p`: the mean by the covariance's lower factor (returned first, by rows) and every other
    /// number by its own scale, one for a logarithm and the coordinate's standard deviation for an
    /// entry of `C` or `U`. The mean's own coordinates differ by the posterior's conditioning.
    pub(crate) fn units(self, k: usize, p: &[f64]) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let covariance = self.covariance(k, p);
        let factor = mantra_model::cholesky(&covariance)?;
        let sd: Vec<f64> = (0..k).map(|i| covariance[i][i].sqrt()).collect();
        let scales = match self {
            Self::MeanField => vec![1.0; k],
            Self::LowRank { rank } => (0..k)
                .map(|_| 1.0)
                .chain(sd.iter().flat_map(|s| std::iter::repeat_n(*s, rank)))
                .collect(),
            Self::Structured => sd
                .iter()
                .enumerate()
                .flat_map(|(i, s)| (0..=i).map(move |j| if i == j { 1.0 } else { *s }))
                .collect(),
        };
        Ok((factor, scales))
    }

    /// The length of a subject's parameter vector.
    pub fn parameters(self, k: usize) -> usize {
        k + match self {
            Self::MeanField => k,
            Self::LowRank { rank } => k + k * rank,
            Self::Structured => k * (k + 1) / 2,
        }
    }

    /// The length of the standard normal noise behind one draw.
    pub fn noise(self, k: usize) -> usize {
        match self {
            Self::LowRank { rank } => k + rank,
            Self::MeanField | Self::Structured => k,
        }
    }

    /// The draw `m + A e`.
    pub fn draw(self, k: usize, p: &[f64], e: &[f64]) -> Vec<f64> {
        let (mean, rest) = p.split_at(k);
        (0..k)
            .map(|i| {
                mean[i]
                    + match self {
                        Self::MeanField => math::exp(rest[i]) * e[i],
                        Self::LowRank { rank } => {
                            math::exp(rest[i]) * e[i]
                                + (0..rank)
                                    .map(|r| rest[k + i * rank + r] * e[k + r])
                                    .sum::<f64>()
                        }
                        Self::Structured => {
                            (0..i).map(|j| rest[lower(i, j)] * e[j]).sum::<f64>()
                                + math::exp(rest[lower(i, i)]) * e[i]
                        }
                    }
            })
            .collect()
    }

    /// Adds `weight * (d draw / d params)' g` to `out`: the pull-back of a latent gradient.
    pub fn pull_back(
        self,
        k: usize,
        p: &[f64],
        e: &[f64],
        g: &[f64],
        weight: f64,
        out: &mut [f64],
    ) {
        let rest = &p[k..];
        for i in 0..k {
            let gi = weight * g[i];
            out[i] += gi;
            match self {
                Self::MeanField => out[k + i] += gi * math::exp(rest[i]) * e[i],
                Self::LowRank { rank } => {
                    out[k + i] += gi * math::exp(rest[i]) * e[i];
                    for r in 0..rank {
                        out[2 * k + i * rank + r] += gi * e[k + r];
                    }
                }
                Self::Structured => {
                    for j in 0..i {
                        out[k + lower(i, j)] += gi * e[j];
                    }
                    out[k + lower(i, i)] += gi * math::exp(rest[lower(i, i)]) * e[i];
                }
            }
        }
    }

    /// The posterior covariance.
    pub fn covariance(self, k: usize, p: &[f64]) -> Vec<Vec<f64>> {
        let rest = &p[k..];
        match self {
            Self::MeanField => diagonal(k, |i| math::exp(2.0 * rest[i])),
            Self::LowRank { rank } => {
                let mut s = diagonal(k, |i| math::exp(2.0 * rest[i]));
                for i in 0..k {
                    for j in 0..k {
                        s[i][j] += (0..rank)
                            .map(|r| rest[k + i * rank + r] * rest[k + j * rank + r])
                            .sum::<f64>();
                    }
                }
                s
            }
            Self::Structured => {
                let c = self.structured_factor(k, p);
                (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| (0..=i.min(j)).map(|l| c[i][l] * c[j][l]).sum())
                            .collect()
                    })
                    .collect()
            }
        }
    }

    /// The structured family's lower factor `C`.
    fn structured_factor(self, k: usize, p: &[f64]) -> Vec<Vec<f64>> {
        let rest = &p[k..];
        (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| match j.cmp(&i) {
                        std::cmp::Ordering::Less => rest[lower(i, j)],
                        std::cmp::Ordering::Equal => math::exp(rest[lower(i, i)]),
                        std::cmp::Ordering::Greater => 0.0,
                    })
                    .collect()
            })
            .collect()
    }

    /// `KL(N(m, S) || N(0, I))`, its gradient added to `out`.
    pub fn divergence(self, k: usize, p: &[f64], out: &mut [f64]) -> Result<f64> {
        let (mean, rest) = p.split_at(k);
        let mut value = 0.5 * mean.iter().map(|m| m * m).sum::<f64>() - 0.5 * k as f64;
        for i in 0..k {
            out[i] += mean[i];
        }
        match self {
            Self::MeanField => {
                for i in 0..k {
                    let variance = math::exp(2.0 * rest[i]);
                    value += 0.5 * variance - rest[i];
                    out[k + i] += variance - 1.0;
                }
            }
            Self::Structured => {
                for i in 0..k {
                    for j in 0..i {
                        let c = rest[lower(i, j)];
                        value += 0.5 * c * c;
                        out[k + lower(i, j)] += c;
                    }
                    let log = rest[lower(i, i)];
                    let square = math::exp(2.0 * log);
                    value += 0.5 * square - log;
                    out[k + lower(i, i)] += square - 1.0;
                }
            }
            Self::LowRank { rank } => {
                let s = self.covariance(k, p);
                let factor = mantra_model::cholesky(&s)?;
                let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(&factor)?;
                for i in 0..k {
                    value += 0.5 * s[i][i] - math::ln(factor[i][i]);
                    out[k + i] += math::exp(2.0 * rest[i]) * (1.0 - inverse[i][i]);
                    for r in 0..rank {
                        let through: f64 =
                            (0..k).map(|j| inverse[i][j] * rest[k + j * rank + r]).sum();
                        out[2 * k + i * rank + r] += rest[k + i * rank + r] - through;
                    }
                }
            }
        }
        Ok(value)
    }

    /// The member nearest `N(mean, covariance)`: the mean kept; the mean field takes the
    /// reciprocal of the precision's diagonal (the Kullback-Leibler projection), the low rank
    /// adds the leading directions of what that diagonal leaves.
    pub fn from_gaussian(self, mean: &[f64], covariance: &[Vec<f64>]) -> Result<Vec<f64>> {
        let k = mean.len();
        let factor = mantra_model::cholesky(covariance)?;
        let mut p = mean.to_vec();
        if self == Self::Structured {
            for i in 0..k {
                p.extend_from_slice(&factor[i][..i]);
                p.push(math::ln(factor[i][i]));
            }
            return Ok(p);
        }
        let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(&factor)?;
        let variance: Vec<f64> = (0..k).map(|i| 1.0 / inverse[i][i]).collect();
        p.extend(variance.iter().map(|v| 0.5 * math::ln(*v)));
        if let Self::LowRank { rank } = self {
            let mut rest = covariance.to_vec();
            for i in 0..k {
                rest[i][i] -= variance[i];
            }
            let eigen = mantra_model::eigen::symmetric_eigen(&rest)?;
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&a, &b| eigen.values[b].total_cmp(&eigen.values[a]));
            // A zero column of `U` is a stationary point of its own gradient, so a direction
            // with nothing left starts at a small loading rather than at zero.
            let floor = 1e-3 * variance.iter().copied().fold(0.0, f64::max).sqrt();
            let mut u = vec![0.0; k * rank];
            for (r, &at) in order.iter().take(rank).enumerate() {
                let scale = eigen.values[at].max(0.0).sqrt().max(floor);
                for i in 0..k {
                    u[i * rank + r] = scale * eigen.vectors[at][i];
                }
            }
            p.extend(u);
        }
        Ok(p)
    }

    /// Whether the family has the closed-form Fisher metric [`natural_direction`] reads.
    ///
    /// [`natural_direction`]: Self::natural_direction
    pub fn has_natural_gradient(self) -> bool {
        matches!(self, Self::MeanField | Self::Structured)
    }

    /// The natural-gradient direction at `p` in the family's own moving chart, and its squared
    /// Fisher norm. The chart is `m + C d`, `C (I + Y)` with `Y` lower triangular, in which the
    /// Fisher metric at the point is `|d|^2 + sum_{i>j} Y_ij^2 + 2 sum_i Y_ii^2`, whatever `C`
    /// is. Its zeros are the ordinary gradient's.
    pub fn natural_direction(self, k: usize, p: &[f64], gradient: &[f64]) -> (Vec<f64>, f64) {
        let (gm, gs) = gradient.split_at(k);
        if self == Self::MeanField {
            let mut out = Vec::with_capacity(2 * k);
            out.extend((0..k).map(|i| -math::exp(p[k + i]) * gm[i]));
            out.extend(gs.iter().map(|g| -0.5 * g));
            let norm = out[..k].iter().map(|v| v * v).sum::<f64>()
                + 2.0 * out[k..].iter().map(|v| v * v).sum::<f64>();
            return (out, norm);
        }
        let c = self.structured_factor(k, p);
        let mut out = Vec::with_capacity(gradient.len());
        for j in 0..k {
            let column = c[j..].iter().zip(&gm[j..]);
            out.push(-column.map(|(row, g)| row[j] * g).sum::<f64>());
        }
        // The gradient in `C`'s own entries: the diagonal's slot holds `C_ii dF/dC_ii`.
        let entry = |i: usize, j: usize| {
            if i == j {
                gs[lower(i, i)] / c[i][i]
            } else {
                gs[lower(i, j)]
            }
        };
        let mut norm = out.iter().map(|v| v * v).sum::<f64>();
        for i in 0..k {
            for j in 0..=i {
                let along: f64 = c
                    .iter()
                    .enumerate()
                    .skip(i)
                    .map(|(l, row)| row[i] * entry(l, j))
                    .sum();
                let step = if i == j { -0.5 * along } else { -along };
                norm += if i == j { 2.0 } else { 1.0 } * step * step;
                out.push(step);
            }
        }
        (out, norm)
    }

    /// The point `size` along `direction` (of [`Self::natural_direction`]) from `p`: the mean and
    /// the strict lower part move linearly, each diagonal multiplicatively, so every point is a
    /// member of the family.
    pub fn retract(self, k: usize, p: &[f64], direction: &[f64], size: f64) -> Vec<f64> {
        if self == Self::MeanField {
            return (0..2 * k)
                .map(|i| {
                    p[i] + size
                        * if i < k {
                            math::exp(p[k + i]) * direction[i]
                        } else {
                            direction[i]
                        }
                })
                .collect();
        }
        let c = self.structured_factor(k, p);
        let y = |i: usize, j: usize| {
            let v = size * direction[k + lower(i, j)];
            if i == j {
                math::exp(v)
            } else {
                v
            }
        };
        let mut out: Vec<f64> = (0..k)
            .map(|i| p[i] + size * (0..=i).map(|j| c[i][j] * direction[j]).sum::<f64>())
            .collect();
        for i in 0..k {
            for j in 0..i {
                out.push((j..=i).map(|l| c[i][l] * y(l, j)).sum());
            }
            out.push(p[k + lower(i, i)] + size * direction[k + lower(i, i)]);
        }
        out
    }
}

fn diagonal(k: usize, value: impl Fn(usize) -> f64) -> Vec<Vec<f64>> {
    (0..k)
        .map(|i| {
            (0..k)
                .map(|j| if i == j { value(i) } else { 0.0 })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAMILIES: [PosteriorFamily; 3] = [
        PosteriorFamily::MeanField,
        PosteriorFamily::LowRank { rank: 1 },
        PosteriorFamily::Structured,
    ];

    fn point(family: PosteriorFamily, k: usize) -> Vec<f64> {
        (0..family.parameters(k))
            .map(|i| 0.4 * math::sin(1.7 * i as f64 + 0.5))
            .collect()
    }

    /// `F = 1/2 E|H^(1/2)(w - a)|^2` at fixed noise, plus the divergence: every map the
    /// objective takes, on a function whose expectation is known.
    fn value_and_gradient(
        family: PosteriorFamily,
        k: usize,
        p: &[f64],
        noise: &[Vec<f64>],
    ) -> (f64, Vec<f64>) {
        let mut gradient = vec![0.0; p.len()];
        let mut value = family.divergence(k, p, &mut gradient).unwrap();
        let weight = 1.0 / noise.len() as f64;
        for e in noise {
            let w = family.draw(k, p, e);
            let r: Vec<f64> = (0..k).map(|i| w[i] - 0.3 * (i as f64 + 1.0)).collect();
            let g: Vec<f64> = (0..k)
                .map(|i| (0..k).map(|j| hessian(i, j) * r[j]).sum())
                .collect();
            value += weight * 0.5 * r.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>();
            family.pull_back(k, p, e, &g, weight, &mut gradient);
        }
        (value, gradient)
    }

    fn hessian(i: usize, j: usize) -> f64 {
        if i == j {
            4.0 + i as f64
        } else {
            1.5
        }
    }

    /// Plus and minus `sqrt(d)` along each axis: mean zero and covariance the identity, exactly.
    fn exact_noise(d: usize) -> Vec<Vec<f64>> {
        (0..2 * d)
            .map(|s| {
                (0..d)
                    .map(|i| {
                        if i == s / 2 {
                            (if s % 2 == 0 { 1.0 } else { -1.0 }) * (d as f64).sqrt()
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn every_family_s_gradient_is_its_central_difference() {
        let k = 3;
        for family in FAMILIES {
            let p = point(family, k);
            let noise = exact_noise(family.noise(k));
            let (_, gradient) = value_and_gradient(family, k, &p, &noise);
            for i in 0..p.len() {
                let h = 1e-6;
                let (mut up, mut down) = (p.clone(), p.clone());
                up[i] += h;
                down[i] -= h;
                let difference = (value_and_gradient(family, k, &up, &noise).0
                    - value_and_gradient(family, k, &down, &noise).0)
                    / (2.0 * h);
                assert!(
                    (difference - gradient[i]).abs() < 1e-7 * (1.0 + gradient[i].abs()),
                    "{family:?} {i}: {} vs {difference}",
                    gradient[i]
                );
            }
        }
    }

    /// The divergence is the one of the covariance the family says it has: `1/2 (|m|^2 + tr S -
    /// k - ln|S|)` from the covariance alone.
    #[test]
    fn the_divergence_is_read_from_the_covariance_the_family_reports() {
        let k = 3;
        for family in FAMILIES {
            let p = point(family, k);
            let s = family.covariance(k, &p);
            let factor = mantra_model::cholesky(&s).unwrap();
            let expected = 0.5
                * (p[..k].iter().map(|m| m * m).sum::<f64>()
                    + (0..k)
                        .map(|i| s[i][i] - 1.0 - 2.0 * math::ln(factor[i][i]))
                        .sum::<f64>());
            let got = family.divergence(k, &p, &mut vec![0.0; p.len()]).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{family:?}: {got} {expected}"
            );
            // The draws have that covariance.
            let noise = exact_noise(family.noise(k));
            for i in 0..k {
                for j in 0..k {
                    let sample = noise
                        .iter()
                        .map(|e| {
                            let w = family.draw(k, &p, e);
                            (w[i] - p[i]) * (w[j] - p[j])
                        })
                        .sum::<f64>()
                        / noise.len() as f64;
                    assert!((sample - s[i][j]).abs() < 1e-12, "{family:?} {i}{j}");
                }
            }
        }
    }

    /// On a Gaussian target `H + I` is the posterior precision. Natural-gradient steps reach it,
    /// the last ones at Newton's rate, and the mean field reaches the reciprocal of the
    /// precision's diagonal, not the marginal variance.
    #[test]
    fn natural_gradient_steps_reach_the_exact_gaussian_posterior() {
        let k = 3;
        let precision: Vec<Vec<f64>> = (0..k)
            .map(|i| (0..k).map(|j| hessian(i, j) + f64::from(i == j)).collect())
            .collect();
        let exact = mantra_engine::prior_whitening::inverse_from_cholesky(
            &mantra_model::cholesky(&precision).unwrap(),
        )
        .unwrap();
        for family in [PosteriorFamily::MeanField, PosteriorFamily::Structured] {
            let noise = exact_noise(k);
            let mut p = point(family, k);
            let mut norms = Vec::new();
            for _ in 0..60 {
                let (_, gradient) = value_and_gradient(family, k, &p, &noise);
                let (direction, norm) = family.natural_direction(k, &p, &gradient);
                norms.push(norm.sqrt());
                p = family.retract(k, &p, &direction, 1.0 / norm.sqrt().max(1.0));
            }
            assert!(norms.last().unwrap() < &1e-12, "{family:?}: {norms:?}");
            let s = family.covariance(k, &p);
            for i in 0..k {
                for j in 0..k {
                    let expected = match family {
                        PosteriorFamily::MeanField if i == j => 1.0 / precision[i][i],
                        PosteriorFamily::MeanField => 0.0,
                        _ => exact[i][j],
                    };
                    assert!(
                        (s[i][j] - expected).abs() < 1e-10,
                        "{family:?} {i}{j}: {} vs {expected}",
                        s[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn a_projection_keeps_the_mean_and_the_low_rank_one_leaves_no_zero_column() {
        let covariance = vec![
            vec![0.5, 0.2, 0.1],
            vec![0.2, 0.4, 0.0],
            vec![0.1, 0.0, 0.3],
        ];
        let mean = [0.1, -0.2, 0.3];
        for family in FAMILIES {
            let p = family.from_gaussian(&mean, &covariance).unwrap();
            assert_eq!(p.len(), family.parameters(3));
            assert_eq!(&p[..3], &mean);
        }
        let s = PosteriorFamily::Structured;
        let back = s.covariance(3, &s.from_gaussian(&mean, &covariance).unwrap());
        for (a, b) in back.iter().flatten().zip(covariance.iter().flatten()) {
            assert!((a - b).abs() < 1e-14);
        }
        let low = PosteriorFamily::LowRank { rank: 1 };
        let identity = diagonal(3, |_| 0.25);
        let p = low.from_gaussian(&mean, &identity).unwrap();
        assert!(p[6..].iter().any(|u| *u != 0.0));
    }
}
