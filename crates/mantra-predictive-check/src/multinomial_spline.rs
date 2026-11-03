//! The penalized multinomial logit of a binless categorical check (issue #87; `docs/vpc.md`,
//! "Binless categorical checks"): every category's log-odds a cubic P-spline in x (Eilers & Marx
//! 1996), the categories' coefficient vectors summing to zero so that none is a reference, and a
//! second-difference penalty on every category's coefficients.
//!
//! The objective is `NLL + (lambda / 2) sum_k ||D b_k||^2` over the `K` categories present, where
//! `b_K = -(b_1 + ... + b_(K-1))`. It is convex, and strictly so unless the records separate the
//! categories along a direction the penalty leaves free (a straight line in x), in which case it
//! has no finite optimum and the fit fails by name. A category with no record among those fitted
//! has probability zero (the limit of the fit), and the others are fitted alone.

use mantra_types::math;

/// Cubic B-splines on equally spaced knots spanning `[lower, upper]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicBasis {
    pub lower: f64,
    pub upper: f64,
    /// The number of basis functions (at least four).
    pub coefficients: usize,
}

impl CubicBasis {
    pub fn new(lower: f64, upper: f64, coefficients: usize) -> Result<Self, String> {
        if coefficients < 4 {
            return Err("a cubic P-spline needs at least four coefficients".into());
        }
        if !(lower.is_finite() && upper.is_finite() && lower < upper) {
            return Err(
                "a binless categorical fit needs at least two distinct x values in the stratum"
                    .into(),
            );
        }
        Ok(Self {
            lower,
            upper,
            coefficients,
        })
    }

    /// The first nonzero basis function at `x` and the four values from it; `None` outside the
    /// range.
    pub fn row(&self, x: f64) -> Option<(usize, [f64; 4])> {
        if !(x >= self.lower && x <= self.upper) {
            return None;
        }
        let segments = (self.coefficients - 3) as f64;
        let position = (x - self.lower) / (self.upper - self.lower) * segments;
        let s = (position.floor() as usize).min(self.coefficients - 4);
        let u = position - s as f64;
        let v = 1.0 - u;
        Some((
            s,
            [
                v * v * v / 6.0,
                (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0,
                (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0,
                u * u * u / 6.0,
            ],
        ))
    }
}

/// A converged fit.
#[derive(Debug, Clone, PartialEq)]
pub struct MultinomialFit {
    pub basis: CubicBasis,
    /// Per category, its coefficients (all zero for a category with no record).
    pub coefficients: Vec<Vec<f64>>,
    /// Per category, whether it had a record.
    pub present: Vec<bool>,
    pub lambda: f64,
    pub negative_log_likelihood: f64,
    pub penalty: f64,
    /// `negative_log_likelihood + penalty`, the minimized objective.
    pub objective: f64,
    /// `tr((H + lambda S)^-1 H)`, `H` the information of the likelihood at the fit; computed on
    /// request.
    pub edf: Option<f64>,
    pub newton_steps: usize,
}

impl MultinomialFit {
    /// `2 NLL + 2 edf`, where the edf was computed.
    pub fn aic(&self) -> Option<f64> {
        self.edf
            .map(|edf| 2.0 * self.negative_log_likelihood + 2.0 * edf)
    }

    /// The fitted probability of each category at `x`; `None` outside the basis' range.
    pub fn probabilities(&self, x: f64) -> Option<Vec<f64>> {
        let (s, b) = self.basis.row(x)?;
        let eta: Vec<f64> = self
            .coefficients
            .iter()
            .map(|c| (0..4).map(|j| b[j] * c[s + j]).sum())
            .collect();
        let present: Vec<usize> = (0..eta.len()).filter(|k| self.present[*k]).collect();
        let max = present
            .iter()
            .map(|k| eta[*k])
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = present.iter().map(|k| math::exp(eta[*k] - max)).collect();
        let total: f64 = weights.iter().sum();
        let mut out = vec![0.0; eta.len()];
        for (k, w) in present.iter().zip(weights) {
            out[*k] = w / total;
        }
        Some(out)
    }
}

/// The largest number of Newton steps a fit may take.
pub const MAXIMUM_NEWTON_STEPS: usize = 200;

/// The second-difference penalty matrix `D'D` of `q` coefficients.
fn penalty_matrix(q: usize) -> Vec<Vec<f64>> {
    let mut s = vec![vec![0.0; q]; q];
    for r in 0..q - 2 {
        let d = [(r, 1.0), (r + 1, -2.0), (r + 2, 1.0)];
        for (i, a) in d {
            for (j, b) in d {
                s[i][j] += a * b;
            }
        }
    }
    s
}

struct Problem<'a> {
    rows: Vec<(usize, [f64; 4])>,
    /// Each record's category among the present ones.
    category: &'a [usize],
    q: usize,
    /// The number of present categories.
    m: usize,
    s: Vec<Vec<f64>>,
    lambda: f64,
}

impl Problem<'_> {
    /// The coefficients of every present category from the free ones.
    fn full(&self, theta: &[f64]) -> Vec<Vec<f64>> {
        let q = self.q;
        let mut out: Vec<Vec<f64>> = (0..self.m - 1)
            .map(|j| theta[j * q..(j + 1) * q].to_vec())
            .collect();
        let last: Vec<f64> = (0..q)
            .map(|i| -out.iter().map(|b| b[i]).sum::<f64>())
            .collect();
        out.push(last);
        out
    }

    fn penalty(&self, full: &[Vec<f64>]) -> f64 {
        let q = self.q;
        let mut total = 0.0;
        for b in full {
            for r in 0..q - 2 {
                let d = b[r] - 2.0 * b[r + 1] + b[r + 2];
                total += d * d;
            }
        }
        0.5 * self.lambda * total
    }

    /// Each record's probabilities over the present categories and its log-likelihood term.
    fn record(&self, full: &[Vec<f64>], i: usize) -> (Vec<f64>, f64) {
        let (s, b) = self.rows[i];
        let eta: Vec<f64> = full
            .iter()
            .map(|c| (0..4).map(|j| b[j] * c[s + j]).sum())
            .collect();
        let max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = eta.iter().map(|e| math::exp(e - max)).collect();
        let total: f64 = weights.iter().sum();
        let log_normalizer = max + math::ln(total);
        let p: Vec<f64> = weights.iter().map(|w| w / total).collect();
        (p, log_normalizer - eta[self.category[i]])
    }

    fn objective(&self, theta: &[f64]) -> (f64, f64, f64) {
        let full = self.full(theta);
        let nll: f64 = (0..self.rows.len()).map(|i| self.record(&full, i).1).sum();
        let pen = self.penalty(&full);
        (nll + pen, nll, pen)
    }

    /// The gradient, the likelihood's information and the penalized Hessian in the free
    /// coefficients.
    fn derivatives(&self, theta: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let (q, m) = (self.q, self.m);
        let n = (m - 1) * q;
        let full = self.full(theta);
        let last = m - 1;
        let mut g = vec![0.0; n];
        let mut h = vec![vec![0.0; n]; n];
        for i in 0..self.rows.len() {
            let (s, b) = self.rows[i];
            let (p, _) = self.record(&full, i);
            let y = |k: usize| f64::from(u8::from(self.category[i] == k));
            let cov = |j: usize, l: usize| {
                if j == l {
                    p[j] - p[j] * p[l]
                } else {
                    -p[j] * p[l]
                }
            };
            for j in 0..last {
                let r = (p[j] - y(j)) - (p[last] - y(last));
                for a in 0..4 {
                    g[j * q + s + a] += b[a] * r;
                }
                for l in 0..last {
                    let w = cov(j, l) - cov(j, last) - cov(last, l) + cov(last, last);
                    for a in 0..4 {
                        for c in 0..4 {
                            h[j * q + s + a][l * q + s + c] += w * b[a] * b[c];
                        }
                    }
                }
            }
        }
        // The penalty, sum_k b_k' S b_k with b_last = -sum b_j: its Hessian block (j, l) is
        // lambda (delta_jl S + S), its gradient lambda (S b_j - S b_last).
        let mut hp = h.clone();
        for j in 0..last {
            for i in 0..q {
                let sj: f64 = (0..q).map(|c| self.s[i][c] * full[j][c]).sum();
                let sl: f64 = (0..q).map(|c| self.s[i][c] * full[last][c]).sum();
                g[j * q + i] += self.lambda * (sj - sl);
            }
            for l in 0..last {
                let factor = if j == l { 2.0 } else { 1.0 };
                for a in 0..q {
                    for c in 0..q {
                        hp[j * q + a][l * q + c] += self.lambda * factor * self.s[a][c];
                    }
                }
            }
        }
        (g, h, hp)
    }
}

fn solve_lower(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
        y[i] = (b[i] - s) / l[i][i];
    }
    y
}

fn solve_upper_transposed(l: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (y[i] - s) / l[i][i];
    }
    x
}

fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    solve_upper_transposed(l, &solve_lower(l, b))
}

/// The penalized multinomial logit of `categories` (each in `0..k`) at `xs`.
pub fn fit(
    basis: &CubicBasis,
    xs: &[f64],
    categories: &[usize],
    k: usize,
    lambda: f64,
    with_edf: bool,
) -> Result<MultinomialFit, String> {
    let q = basis.coefficients;
    let mut counts = vec![0usize; k];
    for c in categories {
        counts[*c] += 1;
    }
    let present: Vec<bool> = counts.iter().map(|c| *c > 0).collect();
    let index: Vec<usize> = (0..k).filter(|c| present[*c]).collect();
    let m = index.len();
    if m == 0 {
        return Err("no record to fit".into());
    }
    let embed = |full: Vec<Vec<f64>>| {
        let mut out = vec![vec![0.0; q]; k];
        for (j, c) in index.iter().enumerate() {
            out[*c] = full[j].clone();
        }
        out
    };
    if m == 1 {
        return Ok(MultinomialFit {
            basis: basis.clone(),
            coefficients: embed(vec![vec![0.0; q]]),
            present,
            lambda,
            negative_log_likelihood: 0.0,
            penalty: 0.0,
            objective: 0.0,
            edf: with_edf.then_some(0.0),
            newton_steps: 0,
        });
    }
    let local: Vec<usize> = categories
        .iter()
        .map(|c| index.iter().position(|i| i == c).expect("present"))
        .collect();
    let rows = xs
        .iter()
        .map(|x| {
            basis
                .row(*x)
                .ok_or_else(|| format!("x = {x} is outside the basis' range"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let problem = Problem {
        rows,
        category: &local,
        q,
        m,
        s: penalty_matrix(q),
        lambda,
    };
    // Start from the proportions, constant in x (the B-splines sum to one), centred over the
    // present categories.
    let logs: Vec<f64> = index.iter().map(|c| math::ln(counts[*c] as f64)).collect();
    let centre = logs.iter().sum::<f64>() / m as f64;
    let mut theta: Vec<f64> = (0..m - 1)
        .flat_map(|j| std::iter::repeat_n(logs[j] - centre, q))
        .collect();
    let (mut f, _, _) = problem.objective(&theta);
    let mut steps = 0;
    let mut converged = false;
    while steps < MAXIMUM_NEWTON_STEPS {
        let (g, _, hp) = problem.derivatives(&theta);
        let l = mantra_model::cholesky(&hp).map_err(|_| {
            "the penalized Hessian is not positive definite: the records separate the categories along a direction the penalty leaves free".to_string()
        })?;
        let d: Vec<f64> = cholesky_solve(&l, &g).iter().map(|v| -v).collect();
        let decrement: f64 = -g.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>();
        if decrement <= 1e-20 * f.abs().max(1.0) {
            converged = true;
            break;
        }
        let mut t = 1.0;
        let accepted = loop {
            let trial: Vec<f64> = theta.iter().zip(&d).map(|(a, b)| a + t * b).collect();
            let (ft, _, _) = problem.objective(&trial);
            if ft <= f - 1e-4 * t * decrement {
                break Some((trial, ft));
            }
            t *= 0.5;
            if t < 1e-12 {
                break None;
            }
        };
        steps += 1;
        match accepted {
            Some((trial, ft)) => {
                // A step whose predicted decrease and observed change are both within the
                // objective's rounding (`mantra_engine::step_is_undecidable`'s test) is taken and
                // is the last: from there a Newton step is at the objective's precision.
                let scale = f.abs().max(1.0);
                let undecidable =
                    0.5 * decrement <= 1e-12 * scale && (f - ft).abs() <= 1e-12 * scale;
                theta = trial;
                f = ft;
                if undecidable {
                    converged = true;
                    break;
                }
            }
            None => {
                // No step decreases the objective by more than its rounding: the decrement is
                // at the objective's precision.
                converged = decrement <= 1e-10 * f.abs().max(1.0);
                break;
            }
        }
    }
    if !converged {
        return Err(format!(
            "no finite optimum within {MAXIMUM_NEWTON_STEPS} Newton steps: the records separate the categories along a direction the penalty leaves free (a straight line in x)"
        ));
    }
    let (objective, nll, pen) = problem.objective(&theta);
    let edf = if with_edf {
        let (_, h, hp) = problem.derivatives(&theta);
        let l = mantra_model::cholesky(&hp)
            .map_err(|_| "the penalized Hessian is not positive definite at the fit".to_string())?;
        // H is symmetric, so its row c is its column c.
        let mut trace = 0.0;
        for (c, row) in h.iter().enumerate() {
            trace += cholesky_solve(&l, row)[c];
        }
        Some(trace)
    } else {
        None
    };
    Ok(MultinomialFit {
        basis: basis.clone(),
        coefficients: embed(problem.full(&theta)),
        present,
        lambda,
        negative_log_likelihood: nll,
        penalty: pen,
        objective,
        edf,
        newton_steps: steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_basis_is_a_partition_of_unity_and_reproduces_a_line() {
        let basis = CubicBasis::new(0.0, 10.0, 8).unwrap();
        for i in 0..=100 {
            let x = i as f64 / 10.0;
            let (s, b) = basis.row(x).unwrap();
            assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-14, "{x}");
            // Coefficients on a line give that line: the knot abscissae of a uniform cubic basis
            // are the knots shifted by one, (j - 1) dx from the lower edge.
            let dx = 10.0 / 5.0;
            let line: f64 = (0..4).map(|j| b[j] * ((s + j) as f64 - 1.0) * dx).sum();
            assert!((line - x).abs() < 1e-12, "{x}: {line}");
        }
        assert!(basis.row(-0.1).is_none());
        assert!(CubicBasis::new(1.0, 1.0, 6).is_err());
    }

    #[test]
    fn with_a_large_penalty_two_categories_fit_a_logistic_line() {
        // At a large lambda the fit is in the penalty's null space: an unpenalized logistic
        // regression on x, whose score equations hold at the fit.
        let xs: Vec<f64> = (0..40).map(|i| i as f64 / 4.0).collect();
        let ys: Vec<usize> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| usize::from((i * 7919) % 10 < (*x as usize)))
            .collect();
        let basis = CubicBasis::new(0.0, 9.75, 10).unwrap();
        let fit = fit(&basis, &xs, &ys, 2, 1e9, true).unwrap();
        let (mut s0, mut s1) = (0.0, 0.0);
        for (x, y) in xs.iter().zip(&ys) {
            let p = fit.probabilities(*x).unwrap()[1];
            s0 += *y as f64 - p;
            s1 += (*y as f64 - p) * x;
        }
        assert!(s0.abs() < 1e-5 && s1.abs() < 1e-4, "{s0} {s1}");
        assert!((fit.edf.unwrap() - 2.0).abs() < 1e-3, "{:?}", fit.edf);
    }

    #[test]
    fn the_fit_does_not_depend_on_the_order_of_the_categories() {
        let xs: Vec<f64> = (0..60).map(|i| i as f64 / 6.0).collect();
        let ys: Vec<usize> = (0..60).map(|i| (i * 31 + i / 7) % 3).collect();
        let basis = CubicBasis::new(0.0, 59.0 / 6.0, 7).unwrap();
        let a = fit(&basis, &xs, &ys, 3, 2.0, true).unwrap();
        let swapped: Vec<usize> = ys.iter().map(|c| 2 - c).collect();
        let b = fit(&basis, &xs, &swapped, 3, 2.0, true).unwrap();
        assert!((a.objective - b.objective).abs() < 1e-10);
        assert!((a.edf.unwrap() - b.edf.unwrap()).abs() < 1e-8);
        for x in [0.0, 3.3, 9.8] {
            let (pa, pb) = (a.probabilities(x).unwrap(), b.probabilities(x).unwrap());
            for c in 0..3 {
                assert!((pa[c] - pb[2 - c]).abs() < 1e-9);
            }
            assert!((pa.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn an_absent_category_has_probability_zero_and_separation_fails_by_name() {
        let xs: Vec<f64> = (0..20).map(f64::from).collect();
        let ys: Vec<usize> = (0..20).map(|i| (i % 3 == 0) as usize * 2).collect();
        let basis = CubicBasis::new(0.0, 19.0, 6).unwrap();
        let fit_absent = fit(&basis, &xs, &ys, 3, 1.0, false).unwrap();
        assert_eq!(fit_absent.probabilities(5.0).unwrap()[1], 0.0);
        let separated: Vec<usize> = (0..20).map(|i| usize::from(i >= 10)).collect();
        let err = fit(&basis, &xs, &separated, 2, 1.0, false).unwrap_err();
        assert!(err.contains("separate the categories"), "{err}");
    }
}
