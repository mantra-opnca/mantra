//! Counter/key-derived reproducible random streams and Gaussian samplers.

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
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Generates a uniform draw $U \sim \text{Uniform}(0, 1)$.
    pub fn sample_uniform(&mut self) -> f64 {
        self.rng.random_range(f64::MIN_POSITIVE..1.0)
    }

    /// Generates a vector of independent standard normal draws.
    pub fn sample_standard_normal_vector(&mut self, dimension: usize) -> Vec<f64> {
        (0..dimension)
            .map(|_| self.sample_standard_normal())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
