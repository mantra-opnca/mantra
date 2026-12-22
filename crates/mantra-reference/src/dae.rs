//! Independent oracle for semi-explicit index-1 differential-algebraic systems (issue #22, spike
//! E1): `x' = f(t, x, z, p)`, `0 = g(t, x, z, p)` with `g_z` nonsingular.
//!
//! Algorithmically unrelated to both routes the spike measures (`mantra_model`'s nested
//! elimination by Newton and chord steps on a derivative carrier, and diffsol's mass-matrix BDF):
//! the oracle never eliminates `z`. It integrates the whole system by the three-stage Radau IIA
//! collocation method (order 5, stiffly accurate, so `x` and `z` both converge at order 5 on an
//! index-1 system; Hairer and Wanner, *Solving ODEs II*, section VI.1), every stage equation and
//! constraint solved together by full Newton with a central-difference Jacobian and its own
//! Gaussian elimination. Steps are fixed on a mesh through every output time (the first interval
//! graded, `t(s) = t_1 (e^{k s} - 1)/(e^k - 1)`, the later ones uniform), and the mesh is halved
//! until two consecutive meshes agree to a stated accuracy (the Richardson estimate
//! `|y_2N - y_N| / 31` of the finer solution's error). A fixed mesh makes the discrete
//! solution a smooth function of the parameters, so its central differences are derivatives of
//! one discretization.
//!
//! Also: the closed form of a linear DAE with a nontrivial algebraic coupling,
//! `x' = -a x + b z`, `0 = e z - c x - d`, with its exact first and second parameter derivatives
//! by a small second-order jet of its own ([`Jet2`]).

use mantra_types::math;

/// A semi-explicit DAE with its parameters passed explicitly, so the oracle can difference them.
pub trait SemiExplicitDae {
    fn nx(&self) -> usize;
    fn nz(&self) -> usize;
    /// `x' = f(t, x, z, p)`.
    fn f(&self, p: &[f64], t: f64, x: &[f64], z: &[f64], out: &mut [f64]);
    /// `0 = g(t, x, z, p)`.
    fn g(&self, p: &[f64], t: f64, x: &[f64], z: &[f64], out: &mut [f64]);
    /// Each unknown's size below which an error is absolute (`x` then `z`).
    fn scale(&self) -> Vec<f64>;
}

/// The oracle's solution at one time.
#[derive(Debug, Clone)]
pub struct OracleSolution {
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    /// Steps per output interval on the finest mesh.
    pub steps: usize,
    /// `max_k |y_2N,k - y_N,k| / (31 (|y_2N,k| + scale_k))`: the estimated relative error of the
    /// finest solution.
    pub estimated_error: f64,
}

/// Radau IIA, three stages: `c` and `A` (Hairer and Wanner, Table IV.5.6).
fn radau_tableau() -> ([f64; 3], [[f64; 3]; 3]) {
    let s6 = 6.0_f64.sqrt();
    let c = [(4.0 - s6) / 10.0, (4.0 + s6) / 10.0, 1.0];
    let a = [
        [
            (88.0 - 7.0 * s6) / 360.0,
            (296.0 - 169.0 * s6) / 1800.0,
            (-2.0 + 3.0 * s6) / 225.0,
        ],
        [
            (296.0 + 169.0 * s6) / 1800.0,
            (88.0 + 7.0 * s6) / 360.0,
            (-2.0 - 3.0 * s6) / 225.0,
        ],
        [(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
    ];
    (c, a)
}

/// Solves `m u = r` by Gaussian elimination with partial pivoting; `None` if a pivot vanishes.
fn gauss_solve(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let n = r.len();
    for k in 0..n {
        let pivot = (k..n).max_by(|a, b| m[*a][k].abs().total_cmp(&m[*b][k].abs()))?;
        if m[pivot][k] == 0.0 || !m[pivot][k].is_finite() {
            return None;
        }
        m.swap(k, pivot);
        r.swap(k, pivot);
        for i in (k + 1)..n {
            let factor = m[i][k] / m[k][k];
            if factor != 0.0 {
                let (upper, lower) = m.split_at_mut(i);
                for (target, source) in lower[0][k..n].iter_mut().zip(&upper[k][k..n]) {
                    *target -= factor * source;
                }
                r[i] -= factor * r[k];
            }
        }
    }
    let mut u = vec![0.0; n];
    for k in (0..n).rev() {
        let tail: f64 = ((k + 1)..n).map(|j| m[k][j] * u[j]).sum();
        u[k] = (r[k] - tail) / m[k][k];
    }
    Some(u)
}

/// Full Newton on `residual(u) = 0` with a central-difference Jacobian; stops when every update
/// is below `1e-14 (|u_k| + scale_k)`, or, past five steps, when the update is below `1e-11` of
/// that and no longer halving (rounding reached).
fn newton<F>(residual: F, mut u: Vec<f64>, scale: &[f64]) -> Result<Vec<f64>, String>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let n = u.len();
    let mut previous = f64::INFINITY;
    for iteration in 0..60 {
        let r = residual(&u);
        if r.iter().any(|v| !v.is_finite()) {
            return Err("the oracle's residual is not finite".into());
        }
        let mut jacobian = vec![vec![0.0; n]; n];
        for k in 0..n {
            let h = 1e-7 * u[k].abs().max(1e-3);
            let mut up = u.clone();
            let mut down = u.clone();
            up[k] += h;
            down[k] -= h;
            let (rp, rm) = (residual(&up), residual(&down));
            for i in 0..n {
                jacobian[i][k] = (rp[i] - rm[i]) / (2.0 * h);
            }
        }
        let Some(step) = gauss_solve(jacobian, r) else {
            return Err("the oracle's Newton matrix is singular".into());
        };
        let mut size: f64 = 0.0;
        for k in 0..n {
            u[k] -= step[k];
            size = size.max(step[k].abs() / (u[k].abs() + scale[k]));
        }
        if size <= 1e-14 || (iteration >= 5 && size <= 1e-11 && size > 0.5 * previous) {
            return Ok(u);
        }
        previous = size;
    }
    Err("the oracle's Newton iteration did not converge in 60 steps".into())
}

/// A consistent algebraic start: `g(t0, x0, z, p) = 0` solved by the oracle's Newton from
/// `z_guess`.
pub fn consistent_start<D: SemiExplicitDae>(
    dae: &D,
    p: &[f64],
    t0: f64,
    x0: &[f64],
    z_guess: &[f64],
) -> Result<Vec<f64>, String> {
    let nz = dae.nz();
    let scale = dae.scale()[dae.nx()..].to_vec();
    newton(
        |z: &[f64]| {
            let mut out = vec![0.0; nz];
            dae.g(p, t0, x0, z, &mut out);
            out
        },
        z_guess.to_vec(),
        &scale,
    )
}

/// The mesh over `times` (increasing, after time zero) at `N` steps per interval: the first
/// interval graded as `t(s) = t_1 (e^{k s} - 1)/(e^k - 1)` (uniform for `k = 0`), every later one
/// uniform, so each output time is a mesh point.
fn mesh(times: &[f64], grading: f64, steps: usize) -> Vec<f64> {
    let mut out = vec![0.0];
    let mut start = 0.0;
    for (interval, &end) in times.iter().enumerate() {
        for i in 1..=steps {
            let s = i as f64 / steps as f64;
            let t = if interval == 0 && grading != 0.0 {
                end * math::exp_m1(grading * s) / math::exp_m1(grading)
            } else {
                start + (end - start) * s
            };
            out.push(if i == steps { end } else { t });
        }
        start = end;
    }
    out
}

/// A differential and algebraic state `(x, z)`.
pub type DaeState = (Vec<f64>, Vec<f64>);

/// The Radau IIA solution at each of `times` on the fixed mesh of `steps` steps per interval,
/// from `(x0, z0)` at time zero (`z0` must be consistent).
pub fn solve_fixed<D: SemiExplicitDae>(
    dae: &D,
    p: &[f64],
    x0: &[f64],
    z0: &[f64],
    times: &[f64],
    grading: f64,
    steps: usize,
) -> Result<Vec<DaeState>, String> {
    let (nx, nz) = (dae.nx(), dae.nz());
    let m = nx + nz;
    let (c, a) = radau_tableau();
    let scale_one = dae.scale();
    let scale: Vec<f64> = (0..3).flat_map(|_| scale_one.iter().copied()).collect();
    let grid = mesh(times, grading, steps);
    let mut x = x0.to_vec();
    let mut z = z0.to_vec();
    let mut out = Vec::with_capacity(times.len());
    for (index, window) in grid.windows(2).enumerate() {
        let (t, h) = (window[0], window[1] - window[0]);
        let residual = |u: &[f64]| -> Vec<f64> {
            let mut fs = vec![vec![0.0; nx]; 3];
            let mut out = vec![0.0; 3 * m];
            for i in 0..3 {
                let stage = &u[i * m..(i + 1) * m];
                dae.f(p, t + c[i] * h, &stage[..nx], &stage[nx..], &mut fs[i]);
                let mut gi = vec![0.0; nz];
                dae.g(p, t + c[i] * h, &stage[..nx], &stage[nx..], &mut gi);
                out[i * m + nx..(i + 1) * m].copy_from_slice(&gi);
            }
            for i in 0..3 {
                for k in 0..nx {
                    let sum: f64 = (0..3).map(|j| a[i][j] * fs[j][k]).sum();
                    out[i * m + k] = u[i * m + k] - x[k] - h * sum;
                }
            }
            out
        };
        let guess: Vec<f64> = (0..3)
            .flat_map(|_| x.iter().chain(z.iter()).copied().collect::<Vec<_>>())
            .collect();
        let u = newton(residual, guess, &scale)
            .map_err(|e| format!("{e} (step from t = {t:e}, h = {h:e})"))?;
        // Stiffly accurate: the last stage is the step's end.
        x.copy_from_slice(&u[2 * m..2 * m + nx]);
        z.copy_from_slice(&u[2 * m + nx..3 * m]);
        if (index + 1) % steps == 0 {
            out.push((x.clone(), z.clone()));
        }
    }
    Ok(out)
}

/// The oracle at each of `times`: meshes of `initial_steps` per interval, doubled until the
/// Richardson estimate of the finer solution's relative error is below `target` at every time
/// (or `max_steps` is passed, which is an error naming the estimate reached).
#[allow(clippy::too_many_arguments)]
pub fn solve<D: SemiExplicitDae>(
    dae: &D,
    p: &[f64],
    x0: &[f64],
    z0: &[f64],
    times: &[f64],
    grading: f64,
    initial_steps: usize,
    target: f64,
    max_steps: usize,
) -> Result<Vec<OracleSolution>, String> {
    let scale = dae.scale();
    let mut steps = initial_steps.max(1);
    let mut coarse = solve_fixed(dae, p, x0, z0, times, grading, steps)?;
    loop {
        let fine = solve_fixed(dae, p, x0, z0, times, grading, 2 * steps)?;
        steps *= 2;
        let estimates: Vec<f64> = coarse
            .iter()
            .zip(&fine)
            .map(|(c, f)| {
                c.0.iter()
                    .chain(c.1.iter())
                    .zip(f.0.iter().chain(f.1.iter()))
                    .zip(&scale)
                    .map(|((c, f), s)| (f - c).abs() / (31.0 * (f.abs() + s)))
                    .fold(0.0_f64, f64::max)
            })
            .collect();
        let worst = estimates.iter().copied().fold(0.0_f64, f64::max);
        if worst <= target {
            return Ok(fine
                .into_iter()
                .zip(estimates)
                .map(|((x, z), estimated_error)| OracleSolution {
                    x,
                    z,
                    steps,
                    estimated_error,
                })
                .collect());
        }
        if steps >= max_steps {
            return Err(format!(
                "the oracle reached {steps} steps per interval at an estimated relative error of \
                 {worst:e}"
            ));
        }
        coarse = fine;
    }
}

/// A second-order forward jet over a fixed number of parameters: value, gradient and Hessian.
/// The oracle's own, so the closed form's derivatives share no code with the production carriers.
#[derive(Debug, Clone)]
pub struct Jet2 {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

impl Jet2 {
    pub fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; dimension],
            hessian: vec![vec![0.0; dimension]; dimension],
        }
    }

    pub fn variable(value: f64, index: usize, dimension: usize) -> Self {
        let mut jet = Self::constant(value, dimension);
        jet.gradient[index] = 1.0;
        jet
    }

    fn dimension(&self) -> usize {
        self.gradient.len()
    }

    pub fn add(&self, other: &Self) -> Self {
        let d = self.dimension();
        Self {
            value: self.value + other.value,
            gradient: (0..d)
                .map(|i| self.gradient[i] + other.gradient[i])
                .collect(),
            hessian: (0..d)
                .map(|i| {
                    (0..d)
                        .map(|j| self.hessian[i][j] + other.hessian[i][j])
                        .collect()
                })
                .collect(),
        }
    }

    pub fn scale(&self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            gradient: self.gradient.iter().map(|g| g * factor).collect(),
            hessian: self
                .hessian
                .iter()
                .map(|row| row.iter().map(|h| h * factor).collect())
                .collect(),
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1.0))
    }

    pub fn mul(&self, other: &Self) -> Self {
        let d = self.dimension();
        Self {
            value: self.value * other.value,
            gradient: (0..d)
                .map(|i| self.gradient[i] * other.value + self.value * other.gradient[i])
                .collect(),
            hessian: (0..d)
                .map(|i| {
                    (0..d)
                        .map(|j| {
                            self.hessian[i][j] * other.value
                                + self.value * other.hessian[i][j]
                                + self.gradient[i] * other.gradient[j]
                                + self.gradient[j] * other.gradient[i]
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// `phi(self)` from `phi`'s value and first two derivatives at `self.value`.
    fn compose(&self, phi: f64, phi1: f64, phi2: f64) -> Self {
        let d = self.dimension();
        Self {
            value: phi,
            gradient: self.gradient.iter().map(|g| phi1 * g).collect(),
            hessian: (0..d)
                .map(|i| {
                    (0..d)
                        .map(|j| {
                            phi1 * self.hessian[i][j] + phi2 * self.gradient[i] * self.gradient[j]
                        })
                        .collect()
                })
                .collect(),
        }
    }

    pub fn recip(&self) -> Self {
        let v = self.value;
        self.compose(1.0 / v, -1.0 / (v * v), 2.0 / (v * v * v))
    }

    pub fn div(&self, other: &Self) -> Self {
        self.mul(&other.recip())
    }

    pub fn exp(&self) -> Self {
        let e = math::exp(self.value);
        self.compose(e, e, e)
    }
}

/// The linear DAE `x' = -a x + b z`, `0 = e z - c x - d`, parameters `[a, b, c, d, e]`.
pub struct LinearDae;

impl SemiExplicitDae for LinearDae {
    fn nx(&self) -> usize {
        1
    }
    fn nz(&self) -> usize {
        1
    }
    fn f(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = -p[0] * x[0] + p[1] * z[0];
    }
    fn g(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = p[4] * z[0] - p[2] * x[0] - p[3];
    }
    fn scale(&self) -> Vec<f64> {
        vec![1e-12, 1e-12]
    }
}

/// The closed form of [`LinearDae`] from `x(0) = x0`: `z = (c x + d)/e`,
/// `lambda = a - b c / e`, `x_inf = b d / (a e - b c)`, `x = x_inf + (x0 - x_inf) e^{-lambda t}`,
/// returned as jets over the five parameters (exact gradient and Hessian).
pub fn linear_closed_form(p: &[f64; 5], x0: f64, t: f64) -> (Jet2, Jet2) {
    let v: Vec<Jet2> = (0..5).map(|i| Jet2::variable(p[i], i, 5)).collect();
    let (a, b, c, d, e) = (&v[0], &v[1], &v[2], &v[3], &v[4]);
    let lambda = a.sub(&b.mul(c).div(e));
    let x_inf = b.mul(d).div(&a.mul(e).sub(&b.mul(c)));
    let decay = lambda.scale(-t).exp();
    let x = x_inf.add(&Jet2::constant(x0, 5).sub(&x_inf).mul(&decay));
    let z = c.mul(&x).add(d).div(e);
    (x, z)
}

/// The closed form's first derivatives written out by hand (no jet), for the unit test and as the
/// spike's stated formula: with `E = e^{-lambda t}` and `D = a e - b c`,
/// `dx/dθ = dx_inf/dθ (1 - E) - t (x0 - x_inf) E dlambda/dθ` and
/// `dz/dθ = (dc/dθ x + c dx/dθ + dd/dθ)/e - z de/dθ / e`.
pub fn linear_closed_form_gradient(p: &[f64; 5], x0: f64, t: f64) -> ([f64; 5], [f64; 5]) {
    let [a, b, c, d, e] = *p;
    let lambda = a - b * c / e;
    let big_d = a * e - b * c;
    let x_inf = b * d / big_d;
    let decay = math::exp(-lambda * t);
    let x = x_inf + (x0 - x_inf) * decay;
    let z = (c * x + d) / e;
    let d_lambda = [1.0, -c / e, -b / e, 0.0, b * c / (e * e)];
    let d_big_d = [e, -c, -b, 0.0, a];
    let d_bd = [0.0, d, 0.0, b, 0.0];
    let mut dx = [0.0; 5];
    let mut dz = [0.0; 5];
    for k in 0..5 {
        let d_x_inf = d_bd[k] / big_d - b * d * d_big_d[k] / (big_d * big_d);
        dx[k] = d_x_inf * (1.0 - decay) - t * (x0 - x_inf) * decay * d_lambda[k];
        let dc = f64::from(k == 2);
        let dd = f64::from(k == 3);
        let de = f64::from(k == 4);
        dz[k] = (dc * x + c * dx[k] + dd) / e - z * de / e;
    }
    (dx, dz)
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: [f64; 5] = [0.5, 1.0, -0.8, 2.0, 1.0];

    #[test]
    fn closed_form_jet_matches_the_hand_written_gradient() {
        for t in [0.3, 2.0, 7.5] {
            let (x, z) = linear_closed_form(&P, 1.0, t);
            let (dx, dz) = linear_closed_form_gradient(&P, 1.0, t);
            for k in 0..5 {
                assert!((x.gradient[k] - dx[k]).abs() < 1e-13, "dx/dp{k} at {t}");
                assert!((z.gradient[k] - dz[k]).abs() < 1e-13, "dz/dp{k} at {t}");
            }
        }
    }

    #[test]
    fn closed_form_hessian_matches_central_differences_of_the_gradient() {
        let t = 2.0;
        let (x, _) = linear_closed_form(&P, 1.0, t);
        for j in 0..5 {
            let h = 1e-5;
            let (mut up, mut down) = (P, P);
            up[j] += h;
            down[j] -= h;
            let (gp, _) = linear_closed_form_gradient(&up, 1.0, t);
            let (gm, _) = linear_closed_form_gradient(&down, 1.0, t);
            for i in 0..5 {
                let fd = (gp[i] - gm[i]) / (2.0 * h);
                assert!((x.hessian[i][j] - fd).abs() < 1e-7, "d2x/dp{i}dp{j}");
            }
        }
    }

    #[test]
    fn radau_oracle_reaches_the_closed_form() {
        let z0 = consistent_start(&LinearDae, &P, 0.0, &[1.0], &[0.0]).unwrap();
        assert!((z0[0] - (-0.8 + 2.0)).abs() < 1e-14);
        let times = [0.5, 3.0];
        let solutions = solve(&LinearDae, &P, &[1.0], &z0, &times, 0.0, 4, 1e-12, 1 << 12).unwrap();
        for (solution, t) in solutions.iter().zip(times) {
            let (x, z) = linear_closed_form(&P, 1.0, t);
            assert!((solution.x[0] - x.value).abs() < 1e-11, "{solution:?}");
            assert!((solution.z[0] - z.value).abs() < 1e-11, "{solution:?}");
        }
        // A coarse mesh misses by the order-5 error, so the halving is what reaches the value.
        let coarse = solve_fixed(&LinearDae, &P, &[1.0], &z0, &[3.0], 0.0, 1).unwrap();
        let (x, _) = linear_closed_form(&P, 1.0, 3.0);
        assert!((coarse[0].0[0] - x.value).abs() > 1e-6);
        // A target the mesh cannot reach within the step budget is named with what it reached.
        let error = solve(&LinearDae, &P, &[1.0], &z0, &[3.0], 0.0, 1, 0.0, 2).unwrap_err();
        assert!(
            error.contains("steps per interval at an estimated"),
            "{error}"
        );
    }

    /// `x' = 0`, with a constraint `g(z)` chosen per case.
    struct Constraint(fn(f64) -> f64);

    impl SemiExplicitDae for Constraint {
        fn nx(&self) -> usize {
            1
        }
        fn nz(&self) -> usize {
            1
        }
        fn f(&self, _p: &[f64], _t: f64, _x: &[f64], _z: &[f64], out: &mut [f64]) {
            out[0] = 0.0;
        }
        fn g(&self, _p: &[f64], _t: f64, _x: &[f64], z: &[f64], out: &mut [f64]) {
            out[0] = (self.0)(z[0]);
        }
        fn scale(&self) -> Vec<f64> {
            vec![1.0, 1.0]
        }
    }

    #[test]
    fn the_oracle_s_newton_names_each_way_it_fails() {
        let start = |g: fn(f64) -> f64, guess: f64| {
            consistent_start(&Constraint(g), &[], 0.0, &[1.0], &[guess]).unwrap_err()
        };
        // No real root: z^2 + 1 = 0 never converges.
        assert!(start(|z| z * z + 1.0, 0.5).contains("did not converge in 60 steps"));
        // A residual that is not finite at the guess.
        assert!(start(|z| 1.0 / z, 0.0).contains("residual is not finite"));
        // A constant residual has a singular Newton matrix.
        assert!(start(|_| 1.0, 0.5).contains("Newton matrix is singular"));
        // And a constraint with a root is solved.
        let root = consistent_start(&Constraint(|z| z - 0.25), &[], 0.0, &[1.0], &[0.0]).unwrap();
        assert!((root[0] - 0.25).abs() < 1e-15);
    }
}
