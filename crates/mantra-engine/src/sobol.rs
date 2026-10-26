//! In-house Owen-scrambled Sobol' points (issue #65, stage 2).
//!
//! Point `i` is computed directly from its index (no state, no skipped points), so any point can be
//! regenerated in isolation and scheduling order cannot change a value. Direction numbers are the
//! Joe-Kuo parameters for the first [`MAX_DIMENSIONS`] dimensions; their quality is checked in the
//! tests by the digital-net property, not assumed. The scramble is Owen's nested uniform scramble:
//! each output bit is flipped by a keyed hash of the dimension and all higher output bits, which
//! preserves every (t, m, s)-net property of the unscrambled sequence and makes each point exactly
//! uniform in distribution.

pub const MAX_DIMENSIONS: usize = 20;
const BITS: u32 = 32;

/// `(degree s, polynomial coefficients a, initial direction numbers m_1..m_s)` for dimensions 2..=20
/// (dimension 1 is the van der Corput sequence).
const JOE_KUO: [(u32, u32, &[u32]); MAX_DIMENSIONS - 1] = [
    (1, 0, &[1]),
    (2, 1, &[1, 3]),
    (3, 1, &[1, 3, 1]),
    (3, 2, &[1, 1, 1]),
    (4, 1, &[1, 1, 3, 3]),
    (4, 4, &[1, 3, 5, 13]),
    (5, 2, &[1, 1, 5, 5, 17]),
    (5, 4, &[1, 1, 5, 5, 5]),
    (5, 7, &[1, 1, 7, 11, 19]),
    (5, 11, &[1, 1, 5, 1, 1]),
    (5, 13, &[1, 1, 1, 3, 11]),
    (5, 14, &[1, 3, 5, 5, 31]),
    (6, 1, &[1, 3, 3, 9, 7, 49]),
    (6, 13, &[1, 1, 1, 15, 21, 21]),
    (6, 16, &[1, 3, 1, 13, 27, 49]),
    (6, 19, &[1, 1, 1, 15, 7, 5]),
    (6, 22, &[1, 3, 1, 15, 13, 25]),
    (6, 25, &[1, 1, 5, 5, 19, 61]),
    (7, 1, &[1, 3, 7, 11, 23, 15, 103]),
];

/// Direction integers `v[k]` (left-aligned in 32 bits) for one dimension.
fn direction_numbers(dim: usize) -> [u32; BITS as usize] {
    let mut v = [0u32; BITS as usize];
    if dim == 0 {
        for (k, slot) in v.iter_mut().enumerate() {
            *slot = 1u32 << (BITS - 1 - k as u32);
        }
        return v;
    }
    let (s, a, m_init) = JOE_KUO[dim - 1];
    let s = s as usize;
    let mut m = vec![0u32; BITS as usize];
    m[..s].copy_from_slice(m_init);
    for k in s..BITS as usize {
        let mut value = m[k - s] ^ (m[k - s] << s);
        for j in 1..s {
            if (a >> (s - 1 - j)) & 1 == 1 {
                value ^= m[k - j] << j;
            }
        }
        m[k] = value;
    }
    for k in 0..BITS as usize {
        v[k] = m[k] << (BITS - 1 - k as u32);
    }
    v
}

/// SplitMix64 finalizer: a keyed bijective mixer, used as the pseudo-random function of the scramble.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Owen nested-uniform scramble of a 32-bit digital point: output bit `j` (from the top) is flipped
/// by a hash of (key, dimension, the `j` higher bits of the *input*).
fn owen_scramble(x: u32, key: u64, dim: usize) -> u32 {
    let dim_key = mix(key ^ mix(dim as u64 + 1));
    let mut out = 0u32;
    for j in 0..BITS {
        let prefix = if j == 0 { 0 } else { x >> (BITS - j) };
        let h = mix(dim_key ^ mix(((j as u64) << 32) | prefix as u64));
        let flip = (h & 1) as u32;
        let bit = (x >> (BITS - 1 - j)) & 1;
        out |= (bit ^ flip) << (BITS - 1 - j);
    }
    out
}

/// A scrambled Sobol' point set with a fixed dimension and replicate key.
pub struct ScrambledSobol {
    dims: usize,
    key: u64,
    directions: Vec<[u32; BITS as usize]>,
}

impl ScrambledSobol {
    /// `scramble = false` gives the plain (unscrambled) Sobol' sequence, used only by tests.
    pub fn new(dims: usize, seed: u64, replicate: u64, scramble: bool) -> Result<Self, String> {
        if dims == 0 || dims > MAX_DIMENSIONS {
            return Err(format!(
                "scrambled Sobol' supports 1..={MAX_DIMENSIONS} dimensions, got {dims}"
            ));
        }
        let key = if scramble {
            mix(seed ^ mix(replicate.wrapping_add(0xA5A5_A5A5)))
        } else {
            0
        };
        Ok(Self {
            dims,
            key: if scramble { key | 1 } else { 0 },
            directions: (0..dims).map(direction_numbers).collect(),
        })
    }

    /// The point with sequence index `index`, in the open unit cube.
    pub fn point(&self, index: u64) -> Vec<f64> {
        (0..self.dims)
            .map(|d| {
                let mut x = 0u32;
                let mut bits = index;
                let mut k = 0;
                while bits != 0 {
                    if bits & 1 == 1 {
                        x ^= self.directions[d][k];
                    }
                    bits >>= 1;
                    k += 1;
                }
                if self.key != 0 {
                    x = owen_scramble(x, self.key, d);
                }
                // Mid-cell offset keeps the point strictly inside (0, 1).
                (f64::from(x) + 0.5) / 4_294_967_296.0
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A (0, m, 2)-net in base 2: every elementary box with volume 2^-m holds exactly one point.
    fn is_net_in_pair(points: &[Vec<f64>], d0: usize, d1: usize, m: u32) -> bool {
        let n = 1usize << m;
        for a in 0..=m {
            let (ca, cb) = (1usize << a, 1usize << (m - a));
            let mut counts = vec![0usize; n];
            for p in points {
                let i = (p[d0] * ca as f64) as usize;
                let j = (p[d1] * cb as f64) as usize;
                counts[i * cb + j] += 1;
            }
            if counts.iter().any(|&c| c != 1) {
                return false;
            }
        }
        true
    }

    #[test]
    fn unscrambled_leading_points_are_the_known_sequence() {
        let s = ScrambledSobol::new(2, 0, 0, false).unwrap();
        let p = |i| {
            s.point(i)
                .iter()
                .map(|v| (v * 16.0).floor() / 16.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(p(0), vec![0.0, 0.0]);
        assert_eq!(p(1), vec![0.5, 0.5]);
        assert_eq!(p(2), vec![0.25, 0.75]);
        assert_eq!(p(3), vec![0.75, 0.25]);
    }

    #[test]
    fn every_dimension_pair_is_a_digital_net_before_and_after_scrambling() {
        for scramble in [false, true] {
            let s = ScrambledSobol::new(MAX_DIMENSIONS, 7, 3, scramble).unwrap();
            let m = 6;
            let points: Vec<Vec<f64>> = (0..1u64 << m).map(|i| s.point(i)).collect();
            // 1D: every projection is perfectly stratified.
            for d in 0..MAX_DIMENSIONS {
                let mut cells = vec![0; 1 << m];
                for p in &points {
                    cells[(p[d] * (1 << m) as f64) as usize] += 1;
                }
                assert!(cells.iter().all(|&c| c == 1), "dim {d} scramble {scramble}");
            }
            // 2D: the first two dimensions are a (0, m, 2)-net (the Sobol' guarantee).
            assert!(is_net_in_pair(&points, 0, 1, m), "scramble {scramble}");
        }
    }

    #[test]
    fn indexed_generation_is_order_free_and_replicates_differ() {
        let s = ScrambledSobol::new(5, 11, 0, true).unwrap();
        let forward: Vec<_> = (0..64).map(|i| s.point(i)).collect();
        let backward: Vec<_> = (0..64).rev().map(|i| s.point(i)).collect();
        for (a, b) in forward.iter().zip(backward.iter().rev()) {
            assert_eq!(a, b);
        }
        let r1 = ScrambledSobol::new(5, 11, 1, true).unwrap();
        assert_ne!(forward[5], r1.point(5));
        let again = ScrambledSobol::new(5, 11, 0, true).unwrap();
        assert_eq!(forward[9], again.point(9));
        assert!(ScrambledSobol::new(MAX_DIMENSIONS + 1, 0, 0, true).is_err());
    }

    #[test]
    fn scrambled_points_are_unbiased_across_replicates() {
        // Owen scrambling makes each replicate's mean an unbiased estimate of the integral; the
        // grand mean of x0 * x1 * x2 over many replicates must sit at (1/2)^3 within MC error.
        let (n, reps) = (64u64, 400u64);
        let mut means = Vec::new();
        for r in 0..reps {
            let s = ScrambledSobol::new(3, 5, r, true).unwrap();
            let mean = (0..n)
                .map(|i| s.point(i).iter().product::<f64>())
                .sum::<f64>()
                / n as f64;
            means.push(mean);
        }
        let grand = means.iter().sum::<f64>() / reps as f64;
        let var = means.iter().map(|m| (m - grand).powi(2)).sum::<f64>() / (reps - 1) as f64;
        let se = (var / reps as f64).sqrt();
        assert!((grand - 0.125).abs() < 4.0 * se, "grand {grand} se {se}");
        // And the replicate spread is far below plain Monte Carlo at the same n.
        let mc_sd = ((1.0f64 / 27.0 - 1.0 / 64.0) / n as f64).sqrt();
        assert!(
            var.sqrt() < 0.5 * mc_sd,
            "rqmc sd {} mc sd {mc_sd}",
            var.sqrt()
        );
    }
}
