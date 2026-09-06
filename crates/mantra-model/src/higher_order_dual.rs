//! Fourth-order forward-mode dual number (`HigherOrderDual`), the issue #27 extension of
//! `SecondOrderDual`'s "hyper-dual number" contract. Rather than hand-deriving one closed-form
//! propagation formula per operator per order (which `SecondOrderDual`'s second-order rules do,
//! and which becomes rapidly more error-prone at third/fourth order — a multiply's fourth-order
//! rule alone has dozens of product-rule terms if written out by hand), every propagation rule
//! here is an instance of exactly two well-known combinatorial identities:
//!
//! 1. **The generalized (multivariate) Leibniz product rule**: for `h = f*g`, the mixed partial
//!    derivative along a list of directions `idx = [i_0, .., i_{k-1}]` is
//!    `sum over subsets S of positions {0..k}` of `(d^|S| f at idx[S]) * (d^(k-|S|) g at
//!    idx[complement(S)])`. This is the ordinary two-term product rule applied one derivative at
//!    a time, generalized; [`leibniz_sum`] implements it directly by enumerating the (at most
//!    `2^4 = 16`) subsets.
//! 2. **Faà di Bruno via a first-derivative recursion**: for `h = phi(f)` where `phi` is a scalar
//!    function whose own derivative sequence `[phi(x0), phi'(x0), phi''(x0), ...]` at the base
//!    point is known in closed form, `dh/dx_{i0} = phi'(f) * df/dx_{i0}` lets every higher mixed
//!    partial of `h` be written as a Leibniz product of `phi'(f)` (itself composed recursively,
//!    one order shallower) and a "shifted" copy of `f`'s own tensor. [`compose_scalar`]
//!    implements this once, generically; `exp`, `log`, `sin`, `cos`, `asin`, `atan`, `sqrt`,
//!    `abs`, `lgamma`, and `digamma` are each just a 5-element derivative-sequence closed form fed
//!    into it (the `sin_outer`/`cos_outer`/etc. functions in `crate::lib`, shared with
//!    `ForwardValue`/`SecondOrderDual` so each closed form is derived once, not per type). The
//!    grammar's other new operators (`tan`, hyperbolic/inverse-hyperbolic, `logit`, `expit`,
//!    `pow`, `softplus`, `relu`, `negate`) are pure compositions of these plus arithmetic and need
//!    no new closed form at all — see `docs/model-ir.md`. `standard_normal_cdf` remains an
//!    inherent method, not part of the `DualNumber` trait, since the expression grammar has no use
//!    for it.
//!
//! `reciprocal` (needed for `divide` and for `sqrt`'s use inside the censored-likelihood
//! composition) is its own small recursion: differentiating `r*g = 1` (a constant, so all
//! derivatives above order 0 vanish) isolates each order of `r` in terms of *strictly lower*
//! orders of `r` and `g`'s own tensor, computed order-by-order.
//!
//! This design deliberately trades a larger, denser data structure (dense `d1`/`d2`/`d3`/`d4`
//! tensors, `O(dimension^4)`) for a *smaller, single, independently-checkable combinatorial core*
//! — appropriate here because this crate's coordinate dimension (fixed effects + residual
//! parameters + random effects) is small for the one-compartment vertical slice, and because
//! validated correctness matters far more than asymptotic cost (see `AGENTS.md`, `CLAUDE.md`
//! testing philosophy). See `docs/architecture.md` and `validation/derivatives/README.md` for the
//! validation evidence (index-symmetry/Clairaut checks, an independent finite-difference oracle,
//! and cross-checks against the already-shipped `SecondOrderDual`-based order-0/1/2 results).

use mantra_types::{MantraError, Result};

use crate::{
    abs_outer, asin_outer, atan_outer, cos_outer, digamma_outer, lgamma_outer, sin_outer,
    sqrt_outer, DualNumber,
};

/// A value together with its exact derivative tensors up to fourth order with respect to a
/// declared coordinate vector. `d1[i]` is `d(value)/dx_i`; `d2[i][j]` is `d²(value)/dx_i/dx_j`;
/// `d3`/`d4` continue the pattern. All tensors are dense and, for an exact function, symmetric
/// under permutation of their indices (Clairaut's theorem) — see the `tests` module for the
/// symmetry checks that guard the propagation rules below.
#[derive(Debug, Clone, PartialEq)]
pub struct HigherOrderDual {
    pub value: f64,
    pub d1: Vec<f64>,
    pub d2: Vec<Vec<f64>>,
    pub d3: Vec<Vec<Vec<f64>>>,
    pub d4: Vec<Vec<Vec<Vec<f64>>>>,
    pub max_order: u8,
}

/// Reads the tensor entry at `idx` (order = `idx.len()`, 0..=4).
fn get(t: &HigherOrderDual, idx: &[usize]) -> f64 {
    match idx.len() {
        0 => t.value,
        1 => t.d1[idx[0]],
        2 => t.d2[idx[0]][idx[1]],
        3 => t.d3[idx[0]][idx[1]][idx[2]],
        4 => t.d4[idx[0]][idx[1]][idx[2]][idx[3]],
        _ => unreachable!("HigherOrderDual only supports orders 0..=4"),
    }
}

/// Writes the tensor entry at `idx` (order = `idx.len()`, 1..=4; order 0 is `t.value` itself).
fn set(t: &mut HigherOrderDual, idx: &[usize], value: f64) {
    match idx.len() {
        1 => t.d1[idx[0]] = value,
        2 => t.d2[idx[0]][idx[1]] = value,
        3 => t.d3[idx[0]][idx[1]][idx[2]] = value,
        4 => t.d4[idx[0]][idx[1]][idx[2]][idx[3]] = value,
        _ => unreachable!("set only used for orders 1..=4"),
    }
}

/// The generalized Leibniz product-rule sum for `h = f*g` at index list `idx`: sums, over every
/// subset `S` of the `idx` positions, `(f at idx[S]) * (g at idx[complement(S)])`. When
/// `exclude_full_set` is set, the `S = idx` term (which would read `g`'s order-0 value only when
/// `idx` is nonempty) is skipped — used by [`reciprocal`], which needs exactly this sum's "all
/// strictly lower order" part to isolate its own unknown highest-order term.
fn leibniz_sum(
    f: &HigherOrderDual,
    g: &HigherOrderDual,
    idx: &[usize],
    exclude_full_set: bool,
) -> f64 {
    let k = idx.len();
    let limit: u32 = 1 << k;
    let mut total = 0.0;
    for mask in 0..limit {
        if exclude_full_set && mask == limit - 1 {
            continue;
        }
        let mut f_idx = Vec::with_capacity(k);
        let mut g_idx = Vec::with_capacity(k);
        for (position, &direction) in idx.iter().enumerate() {
            if (mask >> position) & 1 == 1 {
                f_idx.push(direction);
            } else {
                g_idx.push(direction);
            }
        }
        total += get(f, &f_idx) * get(g, &g_idx);
    }
    total
}

/// The Faà-di-Bruno recursion term for `h = phi(f)` at index list `idx = [i0, rest...]`:
/// `dh/dx_{i0} = phi'(f) * df/dx_{i0}`, so `h` at `idx` equals the Leibniz product of
/// `phi_prime` (`phi'(f)`, already computed one order shallower by the caller) and `f`'s own
/// tensor "shifted" by `i0` (i.e. read at `[i0] ++ (a subset of rest)`), summed over subsets of
/// `rest`.
fn composed_derivative(phi_prime: &HigherOrderDual, f: &HigherOrderDual, idx: &[usize]) -> f64 {
    let i0 = idx[0];
    let rest = &idx[1..];
    let m = rest.len();
    let limit: u32 = 1 << m;
    let mut total = 0.0;
    for mask in 0..limit {
        let mut phi_idx = Vec::with_capacity(m);
        let mut f_idx = Vec::with_capacity(m + 1);
        f_idx.push(i0);
        for (position, &direction) in rest.iter().enumerate() {
            if (mask >> position) & 1 == 1 {
                phi_idx.push(direction);
            } else {
                f_idx.push(direction);
            }
        }
        total += get(phi_prime, &phi_idx) * get(f, &f_idx);
    }
    total
}

/// Composes a scalar function `phi` with `f`, given `phi`'s own derivative sequence
/// `outer = [phi(x0), phi'(x0), phi''(x0), ...]` at `x0 = f.value`, up to order `outer.len() - 1`.
/// Implements every transcendental operation this type needs (`exp`, `log`, `sqrt`,
/// `standard_normal_cdf`) through one recursive mechanism: order-`k` entries of `h = phi(f)` are
/// a Leibniz product of `phi'(f)` (recursively composed, one order shallower — `phi'`'s own
/// derivative sequence is just `outer` shifted by one) and `f`'s own tensor. `exp` is the
/// self-referential special case `outer = [e^x0, e^x0, ...]` (since `exp' = exp`), needing no
/// special-casing here.
fn compose_scalar(f: &HigherOrderDual, outer: &[f64]) -> HigherOrderDual {
    let n = f.dimension();
    let max_order = (outer.len() - 1).min(f.max_order as usize);
    let mut h = HigherOrderDual::constant_through_order(outer[0], n, max_order as u8);
    if max_order == 0 {
        return h;
    }
    let phi_prime = compose_scalar(f, &outer[1..]);
    for i in 0..n {
        h.d1[i] = composed_derivative(&phi_prime, f, &[i]);
    }
    if max_order == 1 {
        return h;
    }
    for i in 0..n {
        for j in 0..n {
            h.d2[i][j] = composed_derivative(&phi_prime, f, &[i, j]);
        }
    }
    if max_order == 2 {
        return h;
    }
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                h.d3[i][j][k] = composed_derivative(&phi_prime, f, &[i, j, k]);
            }
        }
    }
    if max_order == 3 {
        return h;
    }
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    h.d4[i][j][k][l] = composed_derivative(&phi_prime, f, &[i, j, k, l]);
                }
            }
        }
    }
    h
}

/// The standard-normal density `phi(x0)` and its next three derivatives, via the closed-form
/// probabilist's-Hermite-polynomial identity `phi^(n)(x) = (-1)^n He_n(x) * phi(x)`
/// (`He_0=1, He_1=x, He_2=x²-1, He_3=x³-3x`) — a standard, independently-verifiable mathematical
/// fact (not a fresh derivation), used both by `standard_normal_cdf` (whose derivatives are
/// *exactly* `phi`'s, one order down — `Phi' = phi` — matching this crate's existing exact-vs.
/// -approximated-CDF convention, see `mantra-engine::likelihood_derivatives`) and directly.
fn standard_normal_density_derivatives(x: f64) -> [f64; 4] {
    let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let he0 = 1.0;
    let he1 = x;
    let he2 = x * x - 1.0;
    let he3 = x * x * x - 3.0 * x;
    [phi * he0, -phi * he1, phi * he2, -phi * he3]
}

impl HigherOrderDual {
    fn dimension_zeros(dimension: usize, max_order: u8) -> Self {
        HigherOrderDual {
            value: 0.0,
            d1: vec![0.0; dimension],
            d2: vec![vec![0.0; dimension]; dimension],
            d3: vec![vec![vec![0.0; dimension]; dimension]; dimension],
            d4: if max_order >= 4 {
                vec![vec![vec![vec![0.0; dimension]; dimension]; dimension]; dimension]
            } else {
                Vec::new()
            },
            max_order,
        }
    }

    pub fn constant_through_order(value: f64, dimension: usize, max_order: u8) -> Self {
        assert!(max_order <= 4);
        let mut out = Self::dimension_zeros(dimension, max_order);
        out.value = value;
        out
    }

    pub fn truncate_to_third_order(mut self) -> Self {
        self.d4.clear();
        self.max_order = 3;
        self
    }

    /// `1/self`, via the recursion obtained by differentiating `r*self = 1` (a constant): at
    /// index `idx`, the `S = idx` Leibniz term (`r`'s own unknown value at `idx`, times `self`'s
    /// value) is isolated and solved for, using only `r`'s *strictly lower* order entries
    /// (already computed by the preceding order's loop) and `self`'s tensor.
    pub fn reciprocal(&self) -> Self {
        let n = self.dimension();
        let mut r = HigherOrderDual::constant_through_order(1.0 / self.value, n, self.max_order);
        for i in 0..n {
            r.d1[i] = -leibniz_sum(&r, self, &[i], true) / self.value;
        }
        for i in 0..n {
            for j in 0..n {
                r.d2[i][j] = -leibniz_sum(&r, self, &[i, j], true) / self.value;
            }
        }
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    r.d3[i][j][k] = -leibniz_sum(&r, self, &[i, j, k], true) / self.value;
                }
            }
        }
        if self.max_order >= 4 {
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            r.d4[i][j][k][l] =
                                -leibniz_sum(&r, self, &[i, j, k, l], true) / self.value;
                        }
                    }
                }
            }
        }
        r
    }

    /// The standard normal CDF `Phi(self)`, order-0 value from `mantra_engine::normal_cdf`'s own
    /// rational approximation (kept bit-identical to what production already uses for the
    /// *value*), but derivatives *exactly* `phi`'s (via `Phi' = phi`, `Phi'' = phi'`, ...) rather
    /// than the derivative of the approximation's literal formula — the same "exact identity, not
    /// a second uglier approximation" choice `mantra_engine::likelihood_derivatives::censored_from_z`
    /// already documents, extended two more orders via `standard_normal_density_derivatives`'s
    /// closed-form Hermite identity. `normal_cdf_value` is passed in by the caller (mantra-engine
    /// owns `normal_cdf`; this crate doesn't depend on it) rather than duplicated here.
    pub fn standard_normal_cdf(&self, normal_cdf_value: f64) -> Self {
        let [phi0, phi1, phi2, phi3] = standard_normal_density_derivatives(self.value);
        let outer = [normal_cdf_value, phi0, phi1, phi2, phi3];
        compose_scalar(self, &outer)
    }

    pub fn dimension(&self) -> usize {
        self.d1.len()
    }
}

impl DualNumber for HigherOrderDual {
    fn constant(value: f64, dimension: usize) -> Self {
        let mut out = HigherOrderDual::dimension_zeros(dimension, 4);
        out.value = value;
        out
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        HigherOrderDual::dimension(self)
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.dimension();
        let order = self.max_order.min(other.max_order);
        let mut out = HigherOrderDual::dimension_zeros(n, order);
        out.value = self.value + other.value;
        for i in 0..n {
            out.d1[i] = self.d1[i] + other.d1[i];
            for j in 0..n {
                out.d2[i][j] = self.d2[i][j] + other.d2[i][j];
                for k in 0..n {
                    out.d3[i][j][k] = self.d3[i][j][k] + other.d3[i][j][k];
                    if order >= 4 {
                        for l in 0..n {
                            out.d4[i][j][k][l] = self.d4[i][j][k][l] + other.d4[i][j][k][l];
                        }
                    }
                }
            }
        }
        out
    }

    fn subtract(&self, other: &Self) -> Self {
        let n = self.dimension();
        let order = self.max_order.min(other.max_order);
        let mut out = HigherOrderDual::dimension_zeros(n, order);
        out.value = self.value - other.value;
        for i in 0..n {
            out.d1[i] = self.d1[i] - other.d1[i];
            for j in 0..n {
                out.d2[i][j] = self.d2[i][j] - other.d2[i][j];
                for k in 0..n {
                    out.d3[i][j][k] = self.d3[i][j][k] - other.d3[i][j][k];
                    if order >= 4 {
                        for l in 0..n {
                            out.d4[i][j][k][l] = self.d4[i][j][k][l] - other.d4[i][j][k][l];
                        }
                    }
                }
            }
        }
        out
    }

    fn multiply(&self, other: &Self) -> Self {
        let n = self.dimension();
        let order = self.max_order.min(other.max_order);
        let mut out = HigherOrderDual::dimension_zeros(n, order);
        out.value = self.value * other.value;
        for i in 0..n {
            set(&mut out, &[i], leibniz_sum(self, other, &[i], false));
        }
        for i in 0..n {
            for j in 0..n {
                set(&mut out, &[i, j], leibniz_sum(self, other, &[i, j], false));
            }
        }
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    set(
                        &mut out,
                        &[i, j, k],
                        leibniz_sum(self, other, &[i, j, k], false),
                    );
                }
            }
        }
        if order >= 4 {
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            set(
                                &mut out,
                                &[i, j, k, l],
                                leibniz_sum(self, other, &[i, j, k, l], false),
                            );
                        }
                    }
                }
            }
        }
        out
    }

    fn divide(&self, other: &Self) -> Self {
        self.multiply(&other.reciprocal())
    }

    fn scale(&self, factor: f64) -> Self {
        let n = self.dimension();
        let mut out = HigherOrderDual::dimension_zeros(n, self.max_order);
        out.value = self.value * factor;
        for i in 0..n {
            out.d1[i] = self.d1[i] * factor;
            for j in 0..n {
                out.d2[i][j] = self.d2[i][j] * factor;
                for k in 0..n {
                    out.d3[i][j][k] = self.d3[i][j][k] * factor;
                    if self.max_order >= 4 {
                        for l in 0..n {
                            out.d4[i][j][k][l] = self.d4[i][j][k][l] * factor;
                        }
                    }
                }
            }
        }
        out
    }

    fn exp(&self) -> Self {
        let e = self.value.exp();
        compose_scalar(self, &[e, e, e, e, e])
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        let x0 = self.value;
        let outer = [
            x0.ln(),
            1.0 / x0,
            -1.0 / (x0 * x0),
            2.0 / (x0 * x0 * x0),
            -6.0 / (x0 * x0 * x0 * x0),
        ];
        Ok(compose_scalar(self, &outer))
    }

    fn sin(&self) -> Self {
        compose_scalar(self, &sin_outer(self.value))
    }

    fn cos(&self) -> Self {
        compose_scalar(self, &cos_outer(self.value))
    }

    fn asin(&self) -> Result<Self> {
        Ok(compose_scalar(self, &asin_outer(self.value)?))
    }

    fn atan(&self) -> Self {
        compose_scalar(self, &atan_outer(self.value))
    }

    fn sqrt(&self) -> Result<Self> {
        Ok(compose_scalar(self, &sqrt_outer(self.value)?))
    }

    fn abs(&self) -> Self {
        compose_scalar(self, &abs_outer(self.value))
    }

    fn lgamma(&self) -> Result<Self> {
        Ok(compose_scalar(self, &lgamma_outer(self.value)?))
    }

    fn digamma(&self) -> Result<Self> {
        Ok(compose_scalar(self, &digamma_outer(self.value)?))
    }

    fn min(&self, other: &Self) -> Self {
        if self.value < other.value {
            self.clone()
        } else if other.value < self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if self.value > other.value {
            self.clone()
        } else if other.value > self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite()
            && self.d1.iter().all(|x| x.is_finite())
            && self.d2.iter().all(|row| row.iter().all(|x| x.is_finite()))
            && self
                .d3
                .iter()
                .all(|a| a.iter().all(|row| row.iter().all(|x| x.is_finite())))
            && self.d4.iter().all(|a| {
                a.iter()
                    .all(|b| b.iter().all(|row| row.iter().all(|x| x.is_finite())))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(n: usize, index: usize, value: f64) -> HigherOrderDual {
        let mut d = HigherOrderDual::constant(value, n);
        d.d1[index] = 1.0;
        d
    }

    fn assert_symmetric(d: &HigherOrderDual, tolerance: f64) {
        let n = d.dimension();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (d.d2[i][j] - d.d2[j][i]).abs() < tolerance,
                    "d2 asymmetric at ({i},{j})"
                );
                for k in 0..n {
                    let perms = [
                        d.d3[i][j][k],
                        d.d3[i][k][j],
                        d.d3[j][i][k],
                        d.d3[j][k][i],
                        d.d3[k][i][j],
                        d.d3[k][j][i],
                    ];
                    for p in perms {
                        assert!(
                            (p - d.d3[i][j][k]).abs() < tolerance,
                            "d3 asymmetric at ({i},{j},{k})"
                        );
                    }
                }
            }
        }
    }

    /// Central-difference oracle for an arbitrary scalar function of `n` variables, used to
    /// validate `HigherOrderDual` arithmetic independently of its own combinatorial derivation —
    /// evaluates the *value* only (via `f64` arithmetic mirroring the dual expression), so it
    /// shares no code with `compose_scalar`/`leibniz_sum`.
    fn fd_partial(f: impl Fn(&[f64]) -> f64, x: &[f64], idx: &[usize], h: f64) -> f64 {
        match idx.len() {
            1 => {
                let mut xp = x.to_vec();
                let mut xm = x.to_vec();
                xp[idx[0]] += h;
                xm[idx[0]] -= h;
                (f(&xp) - f(&xm)) / (2.0 * h)
            }
            2 => {
                let (i, j) = (idx[0], idx[1]);
                if i == j {
                    let mut xp = x.to_vec();
                    let mut xm = x.to_vec();
                    xp[i] += h;
                    xm[i] -= h;
                    (f(&xp) - 2.0 * f(x) + f(&xm)) / (h * h)
                } else {
                    let mut pp = x.to_vec();
                    let mut pm = x.to_vec();
                    let mut mp = x.to_vec();
                    let mut mm = x.to_vec();
                    pp[i] += h;
                    pp[j] += h;
                    pm[i] += h;
                    pm[j] -= h;
                    mp[i] -= h;
                    mp[j] += h;
                    mm[i] -= h;
                    mm[j] -= h;
                    (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * h)
                }
            }
            _ => unreachable!("test helper only exercises orders 1 and 2 directly"),
        }
    }

    #[test]
    fn multiply_matches_finite_differences_and_is_symmetric() {
        let n = 3;
        let a = seeded(n, 0, 1.3);
        let b = seeded(n, 1, -0.7);
        let mut c = HigherOrderDual::constant(0.9, n);
        c.d1[2] = 1.0;
        let product = a.multiply(&b).multiply(&c);
        assert_symmetric(&product, 1e-6);

        let f = |x: &[f64]| x[0] * x[1] * x[2];
        let x0 = [1.3, -0.7, 0.9];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (product.d1[i] - fd1).abs() < 1e-6,
                "d1[{i}]={}, fd={fd1}",
                product.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (product.d2[i][j] - fd2).abs() < 1e-4,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    product.d2[i][j]
                );
            }
        }
        // Third derivative of x0*x1*x2 along (0,1,2) is exactly 1 everywhere; a strong,
        // hand-checkable closed-form target independent of any FD stencil.
        assert!((product.d3[0][1][2] - 1.0).abs() < 1e-10);
        assert!((product.d3[0][0][0]).abs() < 1e-10);
        assert!((product.d4[0][1][2][0]).abs() < 1e-10);
    }

    #[test]
    fn divide_recovers_multiplicative_inverse() {
        let n = 2;
        let a = seeded(n, 0, 2.0);
        let one = a.divide(&a);
        assert!((one.value - 1.0).abs() < 1e-12);
        for i in 0..n {
            assert!(one.d1[i].abs() < 1e-9, "d1[{i}]={}", one.d1[i]);
            for j in 0..n {
                assert!(one.d2[i][j].abs() < 1e-8, "d2[{i}][{j}]={}", one.d2[i][j]);
            }
        }
    }

    #[test]
    fn divide_matches_finite_differences() {
        let n = 2;
        let a = seeded(n, 0, 3.0);
        let b = seeded(n, 1, 1.5);
        let quotient = a.divide(&b);
        assert_symmetric(&quotient, 1e-5);
        let f = |x: &[f64]| x[0] / x[1];
        let x0 = [3.0, 1.5];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!((quotient.d1[i] - fd1).abs() < 1e-6);
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (quotient.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    quotient.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn exp_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.4).add(&seeded(n, 1, 0.6).scale(0.5));
        let h = x.exp();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 0.5 * v[1]).exp();
        let x0 = [0.4, 0.6];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
        }
        // exp is its own fourth derivative along a pure direction.
        assert!((h.d4[0][0][0][0] - h.value).abs() < 1e-6);
    }

    #[test]
    fn log_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 2.0).add(&seeded(n, 1, 0.3).scale(3.0));
        let h = x.log().unwrap();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 3.0 * v[1]).ln();
        let x0 = [2.0, 0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-5);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn sqrt_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 4.0).add(&seeded(n, 1, 0.6).scale(2.0));
        let s = x.sqrt().unwrap();
        assert_symmetric(&s, 1e-4);
        let f = |v: &[f64]| (v[0] + 2.0 * v[1]).sqrt();
        let x0 = [4.0, 0.6];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (s.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                s.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (s.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    s.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn sqrt_allows_zero_and_rejects_negative() {
        let zero = HigherOrderDual::constant(0.0, 1).sqrt();
        assert!(
            zero.is_ok(),
            "sqrt(0) should be a defined value, not a domain error"
        );
        let negative = HigherOrderDual::constant(-1.0, 1).sqrt();
        assert!(
            negative.is_err(),
            "sqrt of a negative value should be a domain error"
        );
    }

    #[test]
    fn sin_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.7).add(&seeded(n, 1, -0.3).scale(1.5));
        let h = x.sin();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 1.5 * v[1]).sin();
        let x0 = [0.7, -0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
        // sin is its own fourth derivative along a pure direction.
        assert!((h.d4[0][0][0][0] - x.value.sin()).abs() < 1e-6);
    }

    #[test]
    fn cos_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.7).add(&seeded(n, 1, -0.3).scale(1.5));
        let h = x.cos();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 1.5 * v[1]).cos();
        let x0 = [0.7, -0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn asin_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.2).add(&seeded(n, 1, 0.1).scale(0.5));
        let h = x.asin().unwrap();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 0.5 * v[1]).asin();
        let x0 = [0.2, 0.1];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-5);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn asin_domain_errors_only_beyond_the_boundary() {
        assert!(
            HigherOrderDual::constant(1.5, 1).asin().is_err(),
            "asin(1.5) should be a domain error"
        );
        assert!(
            HigherOrderDual::constant(1.0, 1).asin().is_ok(),
            "asin(1.0) is a defined value; its singular derivative is not a domain error"
        );
    }

    #[test]
    fn atan_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 1.3).add(&seeded(n, 1, -0.8).scale(0.7));
        let h = x.atan();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| (v[0] + 0.7 * v[1]).atan();
        let x0 = [1.3, -0.8];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn abs_matches_finite_differences_away_from_the_kink_and_is_zero_beyond_first_order() {
        let n = 1;
        let x = seeded(n, 0, 2.5);
        let h = x.abs();
        let f = |v: &[f64]| v[0].abs();
        let fd1 = fd_partial(f, &[2.5], &[0], 1e-4);
        assert!((h.d1[0] - fd1).abs() < 1e-6);
        assert!((h.d2[0][0]).abs() < 1e-12);
        assert!((h.d3[0][0][0]).abs() < 1e-12);
        assert!((h.d4[0][0][0][0]).abs() < 1e-12);
    }

    #[test]
    fn abs_kink_convention_is_zero_derivative_at_zero() {
        let h = HigherOrderDual::constant(0.0, 1).abs();
        assert_eq!(h.value, 0.0);
        assert_eq!(h.d1[0], 0.0);
    }

    #[test]
    fn lgamma_matches_finite_differences_and_known_value() {
        let n = 1;
        let x = seeded(n, 0, 5.0);
        let h = x.lgamma().unwrap();
        assert!(
            (h.value - 24.0_f64.ln()).abs() < 1e-9,
            "lgamma(5) should be ln(4!)"
        );
        let f = |v: &[f64]| crate::special_functions::ln_gamma(v[0]);
        let fd1 = fd_partial(f, &[5.0], &[0], 1e-4);
        let fd2 = fd_partial(f, &[5.0], &[0, 0], 1e-3);
        assert!((h.d1[0] - fd1).abs() < 1e-5);
        assert!((h.d2[0][0] - fd2).abs() < 1e-3);
    }

    #[test]
    fn lgamma_domain_error_for_non_positive_values() {
        assert!(HigherOrderDual::constant(0.0, 1).lgamma().is_err());
        assert!(HigherOrderDual::constant(-1.0, 1).lgamma().is_err());
    }

    #[test]
    fn digamma_matches_finite_differences_of_lgamma() {
        let n = 1;
        let x = seeded(n, 0, 3.0);
        let h = x.digamma().unwrap();
        // digamma is lgamma's own first derivative — cross-check against the same FD oracle
        // applied one order down, independent of both closed forms agreeing internally.
        let lgamma_f = |v: &[f64]| crate::special_functions::ln_gamma(v[0]);
        let fd_value = fd_partial(lgamma_f, &[3.0], &[0], 1e-5);
        assert!(
            (h.value - fd_value).abs() < 1e-4,
            "digamma(3)={}, fd={fd_value}",
            h.value
        );

        let f = |v: &[f64]| crate::special_functions::polygamma(0, v[0]);
        let fd1 = fd_partial(f, &[3.0], &[0], 1e-4);
        assert!((h.d1[0] - fd1).abs() < 1e-5);
    }

    #[test]
    fn digamma_domain_error_for_non_positive_values() {
        assert!(HigherOrderDual::constant(0.0, 1).digamma().is_err());
        assert!(HigherOrderDual::constant(-2.0, 1).digamma().is_err());
    }

    #[test]
    fn min_max_select_the_correct_branch_and_average_at_an_exact_tie() {
        let n = 1;
        let mut small = seeded(n, 0, 1.0);
        small.d1[0] = 2.0;
        let mut large = HigherOrderDual::constant(3.0, n);
        large.d1[0] = 5.0;

        let minimum = small.min(&large);
        assert_eq!(minimum.value, 1.0);
        assert_eq!(minimum.d1[0], 2.0);
        let maximum = small.max(&large);
        assert_eq!(maximum.value, 3.0);
        assert_eq!(maximum.d1[0], 5.0);

        // Exact tie: both operands share a value but differ in derivative — the documented
        // convention averages every derivative order, not just the first.
        let mut tie_a = HigherOrderDual::constant(2.0, n);
        tie_a.d1[0] = 1.0;
        let mut tie_b = HigherOrderDual::constant(2.0, n);
        tie_b.d1[0] = 7.0;
        let tie_min = tie_a.min(&tie_b);
        assert_eq!(tie_min.value, 2.0);
        assert_eq!(
            tie_min.d1[0], 4.0,
            "tie should average both operands' derivatives"
        );
        let tie_max = tie_a.max(&tie_b);
        assert_eq!(tie_max.d1[0], 4.0);
    }

    #[test]
    fn standard_normal_cdf_derivative_matches_exact_density() {
        let n = 1;
        let x = seeded(n, 0, 0.5);
        let normal_cdf_value = 0.6914624613; // Phi(0.5), reference value
        let phi = x.standard_normal_cdf(normal_cdf_value);
        assert!((phi.value - normal_cdf_value).abs() < 1e-9);
        let expected_density = (-0.5_f64 * 0.25).exp() / (2.0 * std::f64::consts::PI).sqrt();
        assert!(
            (phi.d1[0] - expected_density).abs() < 1e-12,
            "phi.d1[0]={}, expected={expected_density}",
            phi.d1[0]
        );
    }

    #[test]
    fn reciprocal_tensor_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 1.7).add(&seeded(n, 1, -0.4));
        let r = x.reciprocal();
        assert_symmetric(&r, 1e-6);
    }
}
