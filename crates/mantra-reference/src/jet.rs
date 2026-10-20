//! Independent truncated multivariate Taylor jets (order <= 3), used only as a scientific oracle.
//!
//! A [`Jet3`] carries a value and its dense first, second and third partial derivatives with
//! respect to `m` coordinates. It shares no code with `mantra_model::HigherOrderDual` (packed,
//! graded tensors): everything here is a plain dense Leibniz / Faa di Bruno implementation, so
//! agreement between the two is evidence, not a tautology. Issue #105 uses it to build exact
//! oracles for baseline-carrying kernels whose initial state depends on the parameters
//! (`mantra_reference::nonlinear_ode::michaelis_menten_state_jet`,
//! `zero_order_elimination::zero_order_elimination_jet`, and [`expm_jet`] for linear systems).

use mantra_types::math;
/// Value plus dense derivatives through third order in `m` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Jet3 {
    pub m: usize,
    pub v: f64,
    /// `g[i] = d f / d x_i`.
    pub g: Vec<f64>,
    /// `h[i*m + j] = d^2 f / d x_i d x_j` (symmetric, both halves stored).
    pub h: Vec<f64>,
    /// `t[(i*m + j)*m + k] = d^3 f / d x_i d x_j d x_k` (symmetric, every permutation stored).
    pub t: Vec<f64>,
}

impl Jet3 {
    pub fn constant(m: usize, v: f64) -> Self {
        Jet3 {
            m,
            v,
            g: vec![0.0; m],
            h: vec![0.0; m * m],
            t: vec![0.0; m * m * m],
        }
    }

    /// The coordinate function `x_index`, evaluated at `v`.
    pub fn variable(m: usize, index: usize, v: f64) -> Self {
        let mut jet = Jet3::constant(m, v);
        jet.g[index] = 1.0;
        jet
    }

    pub fn h_at(&self, i: usize, j: usize) -> f64 {
        self.h[i * self.m + j]
    }

    pub fn t_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.t[(i * self.m + j) * self.m + k]
    }

    pub fn add(&self, other: &Jet3) -> Jet3 {
        self.zip(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Jet3) -> Jet3 {
        self.zip(other, |a, b| a - b)
    }

    fn zip(&self, other: &Jet3, f: impl Fn(f64, f64) -> f64) -> Jet3 {
        assert_eq!(self.m, other.m, "jets over different coordinate counts");
        let pair = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| f(*x, *y)).collect();
        Jet3 {
            m: self.m,
            v: f(self.v, other.v),
            g: pair(&self.g, &other.g),
            h: pair(&self.h, &other.h),
            t: pair(&self.t, &other.t),
        }
    }

    pub fn scale(&self, factor: f64) -> Jet3 {
        Jet3 {
            m: self.m,
            v: self.v * factor,
            g: self.g.iter().map(|x| x * factor).collect(),
            h: self.h.iter().map(|x| x * factor).collect(),
            t: self.t.iter().map(|x| x * factor).collect(),
        }
    }

    pub fn neg(&self) -> Jet3 {
        self.scale(-1.0)
    }

    /// Leibniz product rule through third order.
    pub fn mul(&self, other: &Jet3) -> Jet3 {
        assert_eq!(self.m, other.m, "jets over different coordinate counts");
        let m = self.m;
        let (a, b) = (self, other);
        let mut out = Jet3::constant(m, a.v * b.v);
        for i in 0..m {
            out.g[i] = a.v * b.g[i] + a.g[i] * b.v;
            for j in 0..m {
                out.h[i * m + j] =
                    a.v * b.h_at(i, j) + a.h_at(i, j) * b.v + a.g[i] * b.g[j] + a.g[j] * b.g[i];
                for k in 0..m {
                    out.t[(i * m + j) * m + k] = a.v * b.t_at(i, j, k)
                        + a.t_at(i, j, k) * b.v
                        + a.g[i] * b.h_at(j, k)
                        + a.g[j] * b.h_at(i, k)
                        + a.g[k] * b.h_at(i, j)
                        + a.h_at(j, k) * b.g[i]
                        + a.h_at(i, k) * b.g[j]
                        + a.h_at(i, j) * b.g[k];
                }
            }
        }
        out
    }

    /// `f(self)` given `f`, `f'`, `f''`, `f'''` at `self.v` (Faa di Bruno through third order).
    pub fn compose(&self, f0: f64, f1: f64, f2: f64, f3: f64) -> Jet3 {
        let m = self.m;
        let x = self;
        let mut out = Jet3::constant(m, f0);
        for i in 0..m {
            out.g[i] = f1 * x.g[i];
            for j in 0..m {
                out.h[i * m + j] = f1 * x.h_at(i, j) + f2 * x.g[i] * x.g[j];
                for k in 0..m {
                    out.t[(i * m + j) * m + k] = f1 * x.t_at(i, j, k)
                        + f2 * (x.h_at(i, j) * x.g[k]
                            + x.h_at(i, k) * x.g[j]
                            + x.h_at(j, k) * x.g[i])
                        + f3 * x.g[i] * x.g[j] * x.g[k];
                }
            }
        }
        out
    }

    pub fn exp(&self) -> Jet3 {
        let e = math::exp(self.v);
        self.compose(e, e, e, e)
    }

    pub fn ln(&self) -> Jet3 {
        let x = self.v;
        self.compose(math::ln(x), 1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x))
    }

    pub fn recip(&self) -> Jet3 {
        let x = self.v;
        self.compose(
            1.0 / x,
            -1.0 / (x * x),
            2.0 / (x * x * x),
            -6.0 / (x * x * x * x),
        )
    }

    pub fn div(&self, other: &Jet3) -> Jet3 {
        self.mul(&other.recip())
    }

    pub fn add_constant(&self, c: f64) -> Jet3 {
        let mut out = self.clone();
        out.v += c;
        out
    }
}

pub type JetMat = Vec<Vec<Jet3>>;

pub fn jet_mat_zeros(n: usize, m: usize) -> JetMat {
    vec![vec![Jet3::constant(m, 0.0); n]; n]
}

fn jet_mat_identity(n: usize, m: usize) -> JetMat {
    let mut out = jet_mat_zeros(n, m);
    for (i, row) in out.iter_mut().enumerate() {
        row[i] = Jet3::constant(m, 1.0);
    }
    out
}

fn jet_mat_mul(a: &JetMat, b: &JetMat) -> JetMat {
    let n = a.len();
    let m = a[0][0].m;
    let mut out = jet_mat_zeros(n, m);
    for i in 0..n {
        for j in 0..n {
            let mut acc = Jet3::constant(m, 0.0);
            for k in 0..n {
                acc = acc.add(&a[i][k].mul(&b[k][j]));
            }
            out[i][j] = acc;
        }
    }
    out
}

/// `exp(a * t)` for a matrix of jets, by scaling-and-squaring around a Taylor series. Derivatives
/// of the matrix exponential come from the jet arithmetic itself, not from a Frechet-derivative
/// formula, so the result is exact through third order up to series truncation (~1e-16 here).
pub fn expm_jet(a: &JetMat, t: f64) -> JetMat {
    let n = a.len();
    let m = a[0][0].m;
    let scaled: JetMat = a
        .iter()
        .map(|row| row.iter().map(|entry| entry.scale(t)).collect())
        .collect();
    let norm = scaled
        .iter()
        .map(|row| row.iter().map(|entry| entry.v.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mut squarings = 0;
    while norm / f64::from(1u32 << squarings) > 0.25 {
        squarings += 1;
    }
    let factor = 1.0 / f64::from(1u32 << squarings);
    let base: JetMat = scaled
        .iter()
        .map(|row| row.iter().map(|entry| entry.scale(factor)).collect())
        .collect();
    let mut term = jet_mat_identity(n, m);
    let mut sum = jet_mat_identity(n, m);
    for order in 1..=20 {
        term = jet_mat_mul(&term, &base);
        let scale = 1.0 / f64::from(order);
        for i in 0..n {
            for j in 0..n {
                term[i][j] = term[i][j].scale(scale);
                sum[i][j] = sum[i][j].add(&term[i][j]);
            }
        }
    }
    for _ in 0..squarings {
        sum = jet_mat_mul(&sum, &sum);
    }
    sum
}

/// `expm_jet(a, t) * y`.
pub fn jet_mat_vec(a: &JetMat, y: &[Jet3]) -> Vec<Jet3> {
    let m = y[0].m;
    a.iter()
        .map(|row| {
            row.iter()
                .zip(y)
                .fold(Jet3::constant(m, 0.0), |acc, (entry, value)| {
                    acc.add(&entry.mul(value))
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: [f64; 3] = [0.7, 1.3, -0.4];

    fn vars() -> [Jet3; 3] {
        [
            Jet3::variable(3, 0, X[0]),
            Jet3::variable(3, 1, X[1]),
            Jet3::variable(3, 2, X[2]),
        ]
    }

    /// `f = exp(a.x) * x0 * x1` with a hand-derived third derivative for one index triple.
    #[test]
    fn product_and_exp_match_hand_derived_derivatives() {
        let [x0, x1, x2] = vars();
        let arg = x0.scale(0.5).add(&x1.scale(-0.3)).add(&x2.scale(0.2));
        let f = arg.exp().mul(&x0).mul(&x1);
        let e = math::exp(0.5 * X[0] - 0.3 * X[1] + 0.2 * X[2]);
        assert!((f.v - e * X[0] * X[1]).abs() < 1e-14);
        // d/dx2 = 0.2 f
        assert!((f.g[2] - 0.2 * f.v).abs() < 1e-14);
        // d^2/dx0 dx1 of e^{ax} x0 x1 = e ((0.5 x0 + 1)(-0.3 x1 + 1))
        let d01 = e * (0.5 * X[0] + 1.0) * (-0.3 * X[1] + 1.0);
        assert!((f.h_at(0, 1) - d01).abs() < 1e-13);
        // d^3/dx2^3 = 0.2^3 f
        assert!((f.t_at(2, 2, 2) - 0.008 * f.v).abs() < 1e-14);
        // d^3/dx0 dx0 dx1 = e (0.5^2 x0 x1 ... ) via the product of (d/dx0 twice) and (d/dx1 once):
        // g0 = e^{..}(0.5 x0 + 1) x1, so d^2/dx0^2 [x0 e^{0.5 x0}] = e^{..}(0.25 x0 + 1.0)
        let d001 = e * (0.25 * X[0] + 1.0) * (-0.3 * X[1] + 1.0);
        assert!(
            (f.t_at(0, 0, 1) - d001).abs() < 1e-13,
            "{}",
            f.t_at(0, 0, 1)
        );
    }

    #[test]
    fn ln_recip_and_div_match_hand_derived_derivatives() {
        let [x0, x1, _] = vars();
        let f = x0.ln().sub(&x1.ln()); // ln(x0/x1)
        assert!((f.v - math::ln(X[0] / X[1])).abs() < 1e-14);
        assert!((f.g[0] - 1.0 / X[0]).abs() < 1e-14);
        assert!((f.h_at(1, 1) - 1.0 / (X[1] * X[1])).abs() < 1e-14);
        assert!((f.t_at(0, 0, 0) - 2.0 / X[0].powi(3)).abs() < 1e-13);
        let q = x0.div(&x1);
        assert!((q.h_at(0, 1) + 1.0 / (X[1] * X[1])).abs() < 1e-13);
        assert!((q.t_at(0, 1, 1) - 2.0 / X[1].powi(3)).abs() < 1e-13);
    }

    /// `exp(-k t)` for a 1x1 matrix jet must equal the scalar jet `exp(-k t)`.
    #[test]
    fn expm_of_a_scalar_matches_the_scalar_exponential() {
        let k = Jet3::variable(2, 0, 0.35).add(&Jet3::variable(2, 1, 0.1).scale(0.5));
        let a: JetMat = vec![vec![k.neg()]];
        for t in [0.3, 2.0, 11.0] {
            let via_matrix = &expm_jet(&a, t)[0][0];
            let direct = k.scale(-t).exp();
            assert!((via_matrix.v - direct.v).abs() < 1e-13);
            for i in 0..2 {
                assert!((via_matrix.g[i] - direct.g[i]).abs() < 1e-12);
                for j in 0..2 {
                    assert!((via_matrix.h_at(i, j) - direct.h_at(i, j)).abs() < 1e-12);
                    for l in 0..2 {
                        let (a3, b3) = (via_matrix.t_at(i, j, l), direct.t_at(i, j, l));
                        assert!((a3 - b3).abs() < 1e-11 * (1.0 + b3.abs()), "t={t}");
                    }
                }
            }
        }
    }

    /// A two-compartment matrix exponential's jet must agree with central finite differences of
    /// its own value (first and second derivative), which shares no arithmetic with the jet rules.
    #[test]
    fn expm_jet_matches_finite_differences_of_its_value() {
        let build = |x: &[f64; 2]| -> JetMat {
            let m = 2;
            let k10 = Jet3::variable(m, 0, x[0]);
            let k12 = Jet3::variable(m, 1, x[1]);
            let k21 = Jet3::constant(m, 0.2);
            vec![
                vec![k10.add(&k12).neg(), k21.clone()],
                vec![k12.clone(), k21.neg()],
            ]
        };
        let at = |x: [f64; 2]| expm_jet(&build(&x), 3.0)[0][1].clone();
        let x = [0.4, 0.3];
        let centre = at(x);
        let h = 1e-4;
        for i in 0..2 {
            let (mut up, mut down) = (x, x);
            up[i] += h;
            down[i] -= h;
            let (u, d) = (at(up), at(down));
            let fd = (u.v - d.v) / (2.0 * h);
            assert!((centre.g[i] - fd).abs() < 1e-7, "d1[{i}]");
            for j in 0..2 {
                let fd2 = (u.g[j] - d.g[j]) / (2.0 * h);
                assert!((centre.h_at(i, j) - fd2).abs() < 1e-7, "d2[{i}][{j}]");
                for k in 0..2 {
                    let fd3 = (u.h_at(j, k) - d.h_at(j, k)) / (2.0 * h);
                    assert!((centre.t_at(i, j, k) - fd3).abs() < 1e-6, "d3[{i}{j}{k}]");
                }
            }
        }
    }
}
