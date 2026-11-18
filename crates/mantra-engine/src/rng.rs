//! Counter/key-derived reproducible random streams and Gaussian samplers.

use mantra_types::math;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};
use std::f64::consts::PI;

/// Deterministically derives a 32-byte seed for `ChaCha8Rng` from the master seed, run ID,
/// replicate index, subject ID, and stream purpose.
pub fn derive_stream_seed(
    master_seed: u64,
    run_id: Option<&str>,
    replicate: usize,
    subject_id: &str,
    purpose: &str,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"MANTRA_RNG_V1:");
    hasher.update(master_seed.to_le_bytes());
    hasher.update(b":");
    if let Some(run) = run_id {
        hasher.update(run.as_bytes());
    }
    hasher.update(b":");
    hasher.update((replicate as u64).to_le_bytes());
    hasher.update(b":");
    hasher.update(subject_id.as_bytes());
    hasher.update(b":");
    hasher.update(purpose.as_bytes());
    hasher.finalize().into()
}

/// A reproducible random number stream keyed to a specific subject, replicate, and purpose.
#[derive(Debug, Clone)]
pub struct KeyedRng {
    rng: ChaCha8Rng,
    spare: Option<f64>,
}

impl KeyedRng {
    pub fn new(
        master_seed: u64,
        run_id: Option<&str>,
        replicate: usize,
        subject_id: &str,
        purpose: &str,
    ) -> Self {
        let seed = derive_stream_seed(master_seed, run_id, replicate, subject_id, purpose);
        Self {
            rng: ChaCha8Rng::from_seed(seed),
            spare: None,
        }
    }

    /// Generates a standard normal draw $Z \sim \mathcal{N}(0, 1)$ using the Box-Muller transform.
    pub fn sample_standard_normal(&mut self) -> f64 {
        if let Some(val) = self.spare.take() {
            return val;
        }
        let u1: f64 = self.rng.random_range(f64::MIN_POSITIVE..1.0);
        let u2: f64 = self.rng.random_range(0.0..1.0);
        let r = (-2.0 * math::ln(u1)).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * math::sin(theta));
        r * math::cos(theta)
    }

    /// Generates a uniform draw $U \sim \text{Uniform}(0, 1)$.
    pub fn sample_uniform(&mut self) -> f64 {
        self.rng.random_range(f64::MIN_POSITIVE..1.0)
    }

    /// Draws `Exponential(1)`.
    pub fn sample_standard_exponential(&mut self) -> f64 {
        -math::ln(self.sample_uniform())
    }

    /// Draws `Gamma(shape, 1)` exactly (Marsaglia & Tsang, 2000), for any `shape > 0`; a shape
    /// below one is boosted through `Gamma(shape + 1) * U^(1/shape)`.
    pub fn sample_gamma(&mut self, shape: f64) -> f64 {
        debug_assert!(shape > 0.0 && shape.is_finite());
        if shape < 1.0 {
            let boosted = self.sample_gamma(shape + 1.0);
            // `ln U / shape` keeps a tiny shape from underflowing `U^(1/shape)` to a spurious 0
            // before the multiply; the product is still the exact transform.
            return boosted * math::exp(math::ln(self.sample_uniform()) / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.sample_standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = self.sample_uniform();
            if math::ln(u) < 0.5 * x * x + d - d * v + d * math::ln(v) {
                return d * v;
            }
        }
    }

    /// Draws `Beta(a, b)` exactly as `G_a / (G_a + G_b)`.
    pub fn sample_beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.sample_gamma(a);
        let y = self.sample_gamma(b);
        x / (x + y)
    }

    /// Draws `Binomial(n, p)` exactly. Above ten trials it splits on a Beta order statistic
    /// (Knuth, TAOCP 3.4.1 exercise 27), which halves `n` each step and is exact; the residual
    /// `n <= 10` trials are plain Bernoulli draws.
    pub fn sample_binomial(&mut self, n: u64, p: f64) -> u64 {
        debug_assert!((0.0..=1.0).contains(&p));
        let (mut n, mut p, mut k) = (n, p, 0u64);
        while n > 10 {
            if p <= 0.0 {
                return k;
            }
            if p >= 1.0 {
                return k + n;
            }
            let a = 1 + n / 2;
            let b = 1 + n - a;
            let x = self.sample_beta(a as f64, b as f64);
            if x >= p {
                n = a - 1;
                p /= x;
            } else {
                k += a;
                n = b - 1;
                p = (p - x) / (1.0 - x);
            }
        }
        k + (0..n).filter(|_| self.sample_uniform() < p).count() as u64
    }

    /// Draws `Poisson(lambda)` exactly: Knuth's multiplication for small means and, above ten,
    /// the Ahrens–Dieter gamma splitting (`G ~ Gamma(m)` with `m = floor(7 lambda / 8)`; if
    /// `G < lambda` the count is `m + Poisson(lambda - G)`, otherwise `Binomial(m - 1, lambda / G)`).
    pub fn sample_poisson(&mut self, lambda: f64) -> u64 {
        debug_assert!(lambda >= 0.0 && lambda.is_finite());
        let (mut lambda, mut count) = (lambda, 0u64);
        while lambda >= 10.0 {
            let m = (7.0 * lambda / 8.0).floor();
            let g = self.sample_gamma(m);
            if g < lambda {
                count += m as u64;
                lambda -= g;
            } else {
                return count + self.sample_binomial(m as u64 - 1, lambda / g);
            }
        }
        let limit = math::exp(-lambda);
        let mut product = self.sample_uniform();
        let mut draws = 0u64;
        while product > limit {
            draws += 1;
            product *= self.sample_uniform();
        }
        count + draws
    }

    /// Draws the negative binomial with mean `mean` and variance `mean + alpha mean^2` exactly, as
    /// the gamma–Poisson mixture `Poisson(Gamma(1/alpha, alpha mean))`; `alpha = 0` is Poisson.
    pub fn sample_negative_binomial(&mut self, mean: f64, alpha: f64) -> u64 {
        if alpha <= 0.0 || mean <= 0.0 {
            return self.sample_poisson(mean.max(0.0));
        }
        let shape = 1.0 / alpha;
        let lambda = self.sample_gamma(shape) * alpha * mean;
        self.sample_poisson(lambda)
    }

    /// Generates a vector of independent standard normal draws.
    pub fn sample_standard_normal_vector(&mut self, dimension: usize) -> Vec<f64> {
        (0..dimension)
            .map(|_| self.sample_standard_normal())
            .collect()
    }
}

/// Leave-subjects-out fold assignment: the subject ids sorted, shuffled by a keyed draw and
/// dealt round-robin into `folds` folds, so neither the order the subjects are given in nor
/// thread scheduling moves a subject. The draw is keyed by the seed, the events' fingerprint and
/// the caller's stream name, never by a request: model screening (issue #50) and tuning sweeps
/// (issue #176) each name their own stream, and only other data, another seed or another stream
/// redraws the folds.
pub fn leave_subjects_out_folds(
    subjects: &[String],
    folds: usize,
    seed: u64,
    event_fingerprint: &str,
    stream: &str,
) -> std::collections::BTreeMap<String, usize> {
    let mut subjects = subjects.to_vec();
    subjects.sort();
    let mut rng = KeyedRng::new(seed, Some(event_fingerprint), 0, "", stream);
    for i in (1..subjects.len()).rev() {
        let j = (rng.sample_uniform() * (i + 1) as f64).floor() as usize;
        subjects.swap(i, j.min(i));
    }
    subjects
        .into_iter()
        .enumerate()
        .map(|(index, subject)| (subject, index % folds.max(1)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_are_dealt_from_sorted_subjects_and_keyed_by_data_seed_and_stream() {
        let subjects: Vec<String> = (0..10).map(|i| format!("s{i:02}")).collect();
        let mut reversed = subjects.clone();
        reversed.reverse();
        let folds = leave_subjects_out_folds(&subjects, 3, 7, "data-a", "stream-a");
        assert_eq!(
            folds,
            leave_subjects_out_folds(&reversed, 3, 7, "data-a", "stream-a"),
            "the order the subjects are given in moves nothing"
        );
        let mut sizes = [0usize; 3];
        for fold in folds.values() {
            sizes[*fold] += 1;
        }
        assert_eq!(sizes, [4, 3, 3], "dealt round-robin");
        for (seed, data, stream) in [
            (8, "data-a", "stream-a"),
            (7, "data-b", "stream-a"),
            (7, "data-a", "stream-b"),
        ] {
            assert_ne!(
                folds,
                leave_subjects_out_folds(&subjects, 3, seed, data, stream),
                "seed {seed}, data {data}, stream {stream} redraw the folds"
            );
        }
    }

    #[test]
    fn seed_derivation_is_deterministic_and_unique() {
        let s1 = derive_stream_seed(42, Some("run1"), 0, "ID001", "eta");
        let s1_again = derive_stream_seed(42, Some("run1"), 0, "ID001", "eta");
        assert_eq!(s1, s1_again);

        let s2 = derive_stream_seed(43, Some("run1"), 0, "ID001", "eta");
        assert_ne!(s1, s2);

        let s3 = derive_stream_seed(42, Some("run2"), 0, "ID001", "eta");
        assert_ne!(s1, s3);

        let s4 = derive_stream_seed(42, Some("run1"), 1, "ID001", "eta");
        assert_ne!(s1, s4);

        let s5 = derive_stream_seed(42, Some("run1"), 0, "ID002", "eta");
        assert_ne!(s1, s5);

        let s6 = derive_stream_seed(42, Some("run1"), 0, "ID001", "residual");
        assert_ne!(s1, s6);
    }

    fn rng(purpose: &str) -> KeyedRng {
        KeyedRng::new(2024, Some("sampler-tests"), 0, "S1", purpose)
    }

    /// `ln k!` by direct summation (exact enough for the counts used here).
    fn ln_factorial(k: u64) -> f64 {
        (2..=k).map(|i| math::ln(i as f64)).sum()
    }

    /// Pearson chi-square of `draws` (integers) against `pmf` over `0..=upper`, merging cells
    /// whose expected count is below 5 into the tails. Returns `(statistic, degrees_of_freedom)`.
    fn chi_square(draws: &[u64], pmf: &dyn Fn(u64) -> f64, upper: u64) -> (f64, usize) {
        let n = draws.len() as f64;
        let mut observed = vec![0.0; upper as usize + 2];
        for &d in draws {
            observed[(d.min(upper + 1)) as usize] += 1.0;
        }
        let mut expected: Vec<f64> = (0..=upper).map(|k| n * pmf(k)).collect();
        expected.push(n * (1.0 - (0..=upper).map(pmf).sum::<f64>()).max(0.0));
        let (mut cells, mut o_acc, mut e_acc) = (Vec::new(), 0.0, 0.0);
        for (o, e) in observed.into_iter().zip(expected) {
            o_acc += o;
            e_acc += e;
            if e_acc >= 5.0 {
                cells.push((o_acc, e_acc));
                (o_acc, e_acc) = (0.0, 0.0);
            }
        }
        if let Some(last) = cells.last_mut() {
            last.0 += o_acc;
            last.1 += e_acc;
        }
        let statistic = cells.iter().map(|(o, e)| (o - e).powi(2) / e).sum();
        (statistic, cells.len() - 1)
    }

    /// Passes when the statistic is inside `df + 6 sqrt(2 df)`, a one-sided tail far below the 1e-6
    /// level for these degrees of freedom.
    fn chi_square_passes((statistic, df): (f64, usize)) -> bool {
        statistic < df as f64 + 6.0 * (2.0 * df as f64).sqrt()
    }

    fn poisson_pmf(lambda: f64) -> impl Fn(u64) -> f64 {
        move |k| math::exp(k as f64 * math::ln(lambda) - lambda - ln_factorial(k))
    }

    #[test]
    fn poisson_draws_follow_the_exact_pmf_at_small_and_large_means() {
        for lambda in [0.7, 2.5, 9.9, 12.0, 80.0, 400.0] {
            let mut r = rng("poisson");
            let draws: Vec<u64> = (0..200_000).map(|_| r.sample_poisson(lambda)).collect();
            let upper = (lambda + 8.0 * lambda.sqrt()) as u64 + 10;
            let result = chi_square(&draws, &poisson_pmf(lambda), upper);
            assert!(chi_square_passes(result), "Poisson({lambda}): {result:?}");
        }
    }

    #[test]
    fn the_chi_square_check_rejects_the_rounded_gaussian_poisson_it_replaces() {
        // The pre-#82 sampler for a mean above 30: `round(lambda + sqrt(lambda) Z)`. The
        // goodness-of-fit test above must reject it, or that test proves nothing about exactness.
        let lambda = 80.0;
        let mut r = rng("rounded-gaussian");
        let draws: Vec<u64> = (0..200_000)
            .map(|_| {
                (lambda + f64::sqrt(lambda) * r.sample_standard_normal())
                    .round()
                    .max(0.0) as u64
            })
            .collect();
        let upper = (lambda + 8.0 * lambda.sqrt()) as u64 + 10;
        assert!(!chi_square_passes(chi_square(
            &draws,
            &poisson_pmf(lambda),
            upper
        )));
    }

    #[test]
    fn binomial_draws_follow_the_exact_pmf() {
        for (n, p) in [(5u64, 0.5_f64), (37, 0.9), (200, 0.3), (1000, 0.02)] {
            let ln_choose = |k: u64| ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k);
            let pmf = move |k: u64| {
                if k > n {
                    0.0
                } else {
                    math::exp(
                        ln_choose(k) + k as f64 * math::ln(p) + (n - k) as f64 * math::ln(1.0 - p),
                    )
                }
            };
            let mut r = rng("binomial");
            let draws: Vec<u64> = (0..200_000).map(|_| r.sample_binomial(n, p)).collect();
            let result = chi_square(&draws, &pmf, n);
            assert!(chi_square_passes(result), "Binomial({n}, {p}): {result:?}");
        }
        let mut r = rng("binomial-edges");
        assert_eq!(r.sample_binomial(500, 0.0), 0);
        assert_eq!(r.sample_binomial(500, 1.0), 500);
    }

    #[test]
    fn negative_binomial_draws_follow_the_exact_pmf() {
        // Integer size r = 1/alpha keeps the pmf a closed form of factorials.
        for (mean, alpha) in [(6.0, 0.5), (25.0, 0.25), (3.0, 1.0)] {
            let size = (1.0 / alpha) as u64;
            let (r_f, mu) = (size as f64, mean);
            let pmf = move |k: u64| {
                let ln_coefficient =
                    ln_factorial(k + size - 1) - ln_factorial(k) - ln_factorial(size - 1);
                math::exp(
                    ln_coefficient
                        + r_f * math::ln(r_f / (r_f + mu))
                        + k as f64 * math::ln(mu / (r_f + mu)),
                )
            };
            let mut r = rng("negative-binomial");
            let draws: Vec<u64> = (0..200_000)
                .map(|_| r.sample_negative_binomial(mean, alpha))
                .collect();
            let upper = (mean + 10.0 * (mean + alpha * mean * mean).sqrt()) as u64 + 10;
            let result = chi_square(&draws, &pmf, upper);
            assert!(
                chi_square_passes(result),
                "NB(mean {mean}, alpha {alpha}): {result:?}"
            );
        }
    }

    #[test]
    fn gamma_and_beta_draws_match_their_first_three_moments() {
        // Standard errors from the sample size: mean/variance/skewness each within 5 sigma.
        let n = 400_000usize;
        let moments = |draws: &[f64]| {
            let m = draws.iter().sum::<f64>() / n as f64;
            let v = draws.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64;
            let s =
                draws.iter().map(|x| (x - m).powi(3)).sum::<f64>() / n as f64 / math::powf(v, 1.5);
            (m, v, s)
        };
        for shape in [0.3, 0.9, 2.5, 30.0] {
            let mut r = rng("gamma");
            let draws: Vec<f64> = (0..n).map(|_| r.sample_gamma(shape)).collect();
            let (m, v, s) = moments(&draws);
            assert!(
                (m - shape).abs() < 5.0 * (shape / n as f64).sqrt(),
                "Gamma({shape}) mean {m}"
            );
            assert!(
                (v / shape - 1.0).abs()
                    < 5.0 * (2.0 / n as f64 + 6.0 / (shape * n as f64)).sqrt() * 2.0,
                "Gamma({shape}) var {v}"
            );
            assert!(
                (s - 2.0 / shape.sqrt()).abs() < 0.1 * (1.0 + 2.0 / shape.sqrt()),
                "Gamma({shape}) skew {s}"
            );
            assert!(draws.iter().all(|&x| x > 0.0 && x.is_finite()));
        }
        for (a, b) in [(0.5, 2.0), (3.0, 4.0), (20.0, 0.8)] {
            let mut r = rng("beta");
            let draws: Vec<f64> = (0..n).map(|_| r.sample_beta(a, b)).collect();
            let (m, v, _) = moments(&draws);
            let mean = a / (a + b);
            let variance = a * b / ((a + b).powi(2) * (a + b + 1.0));
            assert!(
                (m - mean).abs() < 5.0 * (variance / n as f64).sqrt(),
                "Beta({a},{b}) mean {m}"
            );
            assert!(
                (v / variance - 1.0).abs() < 0.02,
                "Beta({a},{b}) var {v} vs {variance}"
            );
            assert!(draws.iter().all(|&x| (0.0..=1.0).contains(&x)));
        }
    }

    #[test]
    fn normal_draws_match_standard_moments() {
        let mut rng = KeyedRng::new(12345, None, 0, "ID001", "test");
        let n = 50_000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let z = rng.sample_standard_normal();
            sum += z;
            sum_sq += z * z;
        }
        let mean = sum / n as f64;
        let variance = sum_sq / n as f64 - mean * mean;
        assert!(mean.abs() < 0.015, "mean was {mean}");
        assert!((variance - 1.0).abs() < 0.02, "variance was {variance}");
    }
}
