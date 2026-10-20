//! Independent closed-form oracle for linear `GenericOde` fixtures — algorithmically unrelated to
//! both diffsol's adaptive BDF stepper (`mantra_engine::ode`) and to `mantra-model`'s own
//! forward-mode `Expression`/`DualNumber` evaluator, per AGENTS.md's "the production and
//! reference paths may share types, but not scientific algorithms." Ports the deterministic
//! matrix-exponential approach validated in `validation/solver-spike/README.md`
//! (`spikes/diffsol-solver-spike/src/matrix.rs`, scaling-and-squaring plus a fixed-order Taylor
//! sum — never an adaptive/error-controlled step) as a permanent, checked-in reference, rather
//! than reused from that throwaway spike crate.
//!
//! Callers hand-write the linear system's matrix `A(p)` and its parameter derivatives `dA/dp_k`
//! directly from a fixture's own known structure (see
//! `crates/mantra-engine/examples/ode_independent_oracle_validation.rs`) — never derived from the
//! model's own compiled `Expression` tree, which would defeat the independence this oracle is for.
use mantra_types::math;

use std::collections::BTreeMap;

pub type Mat = Vec<Vec<f64>>;

fn zeros(n: usize) -> Mat {
    vec![vec![0.0; n]; n]
}

fn identity(n: usize) -> Mat {
    let mut m = zeros(n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let k = b.len();
    let m = b.first().map_or(0, |row| row.len());
    let mut out = zeros_rect(n, m);
    for i in 0..n {
        for l in 0..k {
            let a_il = a[i][l];
            if a_il == 0.0 {
                continue;
            }
            for j in 0..m {
                out[i][j] += a_il * b[l][j];
            }
        }
    }
    out
}

fn zeros_rect(rows: usize, cols: usize) -> Mat {
    vec![vec![0.0; cols]; rows]
}

fn matvec(a: &Mat, x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(v, xi)| v * xi).sum())
        .collect()
}

/// `exp(a * t)` via scaling-and-squaring with a fixed-order (30-term) Taylor sum: a deterministic
/// evaluation of a well-defined analytic function, never an adaptive/error-controlled ODE step.
pub fn expm(a: &Mat, t: f64) -> Mat {
    let n = a.len();
    let at: Mat = a
        .iter()
        .map(|row| row.iter().map(|x| x * t).collect())
        .collect();
    let norm = at
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    let squarings = math::log2(norm / 0.25).ceil().max(0.0) as u32;
    let scale = 1.0 / 2f64.powi(squarings as i32);
    let scaled: Mat = at
        .iter()
        .map(|row| row.iter().map(|x| x * scale).collect())
        .collect();

    const TERMS: usize = 30;
    let mut sum = identity(n);
    let mut term = identity(n);
    for k in 1..=TERMS {
        term = matmul(&term, &scaled);
        for row in term.iter_mut() {
            for value in row.iter_mut() {
                *value /= k as f64;
            }
        }
        for (sum_row, term_row) in sum.iter_mut().zip(&term) {
            for (s, t) in sum_row.iter_mut().zip(term_row) {
                *s += t;
            }
        }
    }
    let mut result = sum;
    for _ in 0..squarings {
        result = matmul(&result, &result);
    }
    result
}

/// Solves the linear ODE `dy/dt = a * y`, `y(0) = y0`, together with its exact parameter
/// sensitivities `dy/dp_k` for each `da[k] = dA/dp_k` (`dy0/dp_k = 0` throughout — appropriate for
/// a bolus-only initial condition, since a dose amount is data, not a model parameter, and
/// carries no derivative). Builds the block-lower-triangular augmented system
/// `dz/dt = b * z`, `z(0) = [y0; 0; ...; 0]`, where block `0` is `y` and block `k+1` is
/// `dy/dp_k`: `b`'s diagonal blocks are all `a` (`dy/dt = a*y`, `d(dy/dp_k)/dt = a*(dy/dp_k) + ...`)
/// and block `k+1`'s off-diagonal coupling into the `y` columns is `da[k]`. This is an exact
/// closed-form evaluation, `z(t) = expm(b, t) * z(0)` — not a finite-difference or
/// numerically-solved sensitivity equation.
pub fn linear_ode_state_and_sensitivity(
    a: &Mat,
    da: &[Mat],
    y0: &[f64],
    t: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let k = da.len();
    let dim = n * (k + 1);
    let mut b = zeros(dim);
    for block in 0..=k {
        let row = block * n;
        for i in 0..n {
            for j in 0..n {
                b[row + i][row + j] = a[i][j];
            }
        }
        if block > 0 {
            for i in 0..n {
                for j in 0..n {
                    b[row + i][j] = da[block - 1][i][j];
                }
            }
        }
    }
    let mut z0 = vec![0.0; dim];
    z0[..n].copy_from_slice(y0);
    let expb = expm(&b, t);
    let z = matvec(&expb, &z0);
    let y = z[..n].to_vec();
    let sensitivities = (0..k)
        .map(|block| z[(block + 1) * n..(block + 2) * n].to_vec())
        .collect();
    (y, sensitivities)
}

/// Solves the linear ODE `dy/dt = a*y` together with its exact first- *and* second-order
/// parameter sensitivities (`dy/dp_i`, `d²y/dp_i dp_j`) for every `da[i] = dA/dp_i` and
/// `d2a[i][j] = d²A/dp_i dp_j` (`i <= j`; only the upper triangle is read — `d2a` is symmetric).
/// `dy0/dp = d²y0/dp_idp_j = 0` throughout (a bolus dose amount is data, not a model parameter,
/// per `linear_ode_state_and_sensitivity`'s own doc comment). A further block-lower-triangular
/// extension of that function's augmented system: after the `y` and `dy/dp_i` blocks, one more
/// block per `(i,j)` pair (`i<=j`, `K*(K+1)/2` of them for `K = da.len()`) holds `d²y/dp_idp_j`,
/// forced by `da[i]*S1_j + da[j]*S1_i + d2a[i][j]*y` (the standard second-order forward
/// sensitivity equation — this reduces to `2*da[i]*S1_i + d2a[i][i]*y` exactly when `i == j`,
/// since the two coupling terms below then land in the same column block and add). Still one
/// `expm` call — the augmented system stays linear time-invariant at every order.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub fn linear_ode_state_and_second_order_sensitivity(
    a: &Mat,
    da: &[Mat],
    d2a: &[Vec<Mat>],
    y0: &[f64],
    t: f64,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>) {
    let n = a.len();
    let k = da.len();
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|i| (i..k).map(move |j| (i, j))).collect();
    let dim = n * (1 + k + pairs.len());
    let mut b = zeros(dim);

    // Block 0: y.
    for i in 0..n {
        for j in 0..n {
            b[i][j] = a[i][j];
        }
    }
    // Blocks 1..=k: dy/dp_i, identical to `linear_ode_state_and_sensitivity`.
    for kk in 0..k {
        let row = (1 + kk) * n;
        for i in 0..n {
            for j in 0..n {
                b[row + i][row + j] = a[i][j];
                b[row + i][j] = da[kk][i][j];
            }
        }
    }
    // Blocks (1+k).. : d²y/dp_i dp_j for each pair, forced by `da[i]*S1_j + da[j]*S1_i + d2a*y`.
    for (pair_index, &(i, j)) in pairs.iter().enumerate() {
        let row = (1 + k + pair_index) * n;
        let col_i = (1 + i) * n;
        let col_j = (1 + j) * n;
        for a_i in 0..n {
            for a_j in 0..n {
                b[row + a_i][row + a_j] = a[a_i][a_j];
                b[row + a_i][a_j] += d2a[i][j][a_i][a_j];
                b[row + a_i][col_j + a_j] += da[i][a_i][a_j];
                b[row + a_i][col_i + a_j] += da[j][a_i][a_j];
            }
        }
    }

    let mut z0 = vec![0.0; dim];
    z0[..n].copy_from_slice(y0);
    let expb = expm(&b, t);
    let z = matvec(&expb, &z0);

    let y = z[..n].to_vec();
    let first: Vec<Vec<f64>> = (0..k)
        .map(|kk| z[(1 + kk) * n..(2 + kk) * n].to_vec())
        .collect();
    let mut second = vec![vec![vec![0.0; n]; k]; k];
    for (pair_index, &(i, j)) in pairs.iter().enumerate() {
        let row = (1 + k + pair_index) * n;
        let value = z[row..row + n].to_vec();
        second[i][j] = value.clone();
        second[j][i] = value;
    }
    (y, first, second)
}

/// All canonical (sorted, non-decreasing — i.e. combinations-with-repetition) multi-indices of
/// exactly `order` individual-parameter indices drawn from `0..k`. `order = 0` is the single empty
/// multi-index.
fn multi_indices_of_order(k: usize, order: usize) -> Vec<Vec<usize>> {
    fn recurse(
        k: usize,
        order: usize,
        start: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == order {
            out.push(current.clone());
            return;
        }
        for v in start..k {
            current.push(v);
            recurse(k, order, v, current, out);
            current.pop();
        }
    }
    if order == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    recurse(k, order, 0, &mut Vec::new(), &mut out);
    out
}

fn multi_indices_up_to(k: usize, max_order: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new()];
    for order in 1..=max_order {
        out.extend(multi_indices_of_order(k, order));
    }
    out
}

/// Per-individual-parameter differentiation order counts for one multi-index (e.g. `[0, 0, 2]` at
/// `k=4` becomes `[2, 0, 1, 0]`: two derivatives w.r.t. parameter 0, one w.r.t. parameter 2).
fn orders_from(k: usize, idx: &[usize]) -> Vec<u32> {
    let mut orders = vec![0u32; k];
    for &i in idx {
        orders[i] += 1;
    }
    orders
}

/// All `2^m` subsets of the position set `0..m`, each as a sorted list of positions.
fn subsets(m: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(1 << m);
    for mask in 0..(1usize << m) {
        let mut s = Vec::new();
        for bit in 0..m {
            if mask & (1 << bit) != 0 {
                s.push(bit);
            }
        }
        out.push(s);
    }
    out
}

/// Solves the linear ODE `dy/dt = a0*y` together with its exact parameter sensitivities up to
/// `max_order` (design supports any order; issue #30 milestone 3 uses up to 4), for a system
/// matrix built from `k` independent individual-parameter directions — a further generalization of
/// `linear_ode_state_and_sensitivity`/`linear_ode_state_and_second_order_sensitivity` to arbitrary
/// order via the standard multivariate Leibniz product-rule expansion of `d^m(A*y)/dp_{i1}..dp_{im}`
/// (`m` differentiations distributed between `A` and `y` in every possible way: for the `2^m`
/// subsets `S` of derivative positions, `d^{|S|}A/dp_S * d^{m-|S|}y/dp_{complement(S)}`).
/// `a_derivative(orders)` must return `d^{sum(orders)} A / dp_0^{orders[0]} .. dp_{k-1}^{orders[k-1]}`
/// for any per-variable order vector with `sum(orders) <= max_order`, computed by the caller from
/// the fixture's own known closed form (see `ode_higher_order_independent_oracle_validation.rs`'s
/// monomial-derivative helper) — never from the compiled model's `Expression` tree. Still one
/// `expm` call: the augmented system (one block per canonical multi-index up to `max_order`,
/// block-lower-triangular by derivative order) stays linear time-invariant at every order. Returns
/// every sensitivity block keyed by its canonical multi-index (`orders_from`-compatible) — the
/// empty multi-index is `y` itself; single-element multi-indices are the first-order sensitivities
/// `linear_ode_state_and_sensitivity` also returns (here in map form, order-independent of `da`'s
/// call-site ordering there).
pub fn linear_ode_state_and_higher_order_sensitivity(
    a0: &Mat,
    k: usize,
    max_order: usize,
    a_derivative: &dyn Fn(&[u32]) -> Mat,
    y0: &[f64],
    t: f64,
) -> BTreeMap<Vec<usize>, Vec<f64>> {
    let n = a0.len();
    let blocks = multi_indices_up_to(k, max_order);
    let block_index: BTreeMap<Vec<usize>, usize> = blocks
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, idx)| (idx, i))
        .collect();
    let dim = n * blocks.len();
    let mut b = zeros(dim);

    for (block_pos, idx) in blocks.iter().enumerate() {
        let row = block_pos * n;
        // Diagonal: A * S_idx (every block, including y itself, decays/couples through A).
        for i in 0..n {
            for j in 0..n {
                b[row + i][row + j] = a0[i][j];
            }
        }
        let m = idx.len();
        if m == 0 {
            continue;
        }
        for subset in subsets(m) {
            if subset.is_empty() {
                continue; // the diagonal A*S_idx term, already set above.
            }
            let sub_values: Vec<usize> = subset.iter().map(|&p| idx[p]).collect();
            let coefficient = a_derivative(&orders_from(k, &sub_values));
            if subset.len() == m {
                // Full set: the `d^m A * y` term, couples into the y block (block 0).
                for i in 0..n {
                    for j in 0..n {
                        b[row + i][j] += coefficient[i][j];
                    }
                }
                continue;
            }
            let mut complement: Vec<usize> = (0..m)
                .filter(|p| !subset.contains(p))
                .map(|p| idx[p])
                .collect();
            complement.sort_unstable();
            let col = block_index[&complement] * n;
            for i in 0..n {
                for j in 0..n {
                    b[row + i][col + j] += coefficient[i][j];
                }
            }
        }
    }

    let mut z0 = vec![0.0; dim];
    z0[..n].copy_from_slice(y0);
    let expb = expm(&b, t);
    let z = matvec(&expb, &z0);

    blocks
        .into_iter()
        .enumerate()
        .map(|(block_pos, idx)| {
            let row = block_pos * n;
            (idx, z[row..row + n].to_vec())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_scalar_matches_exp_decay() {
        let k = 0.37_f64;
        let t = 2.5_f64;
        let a: Mat = vec![vec![-k]];
        let m = expm(&a, t);
        let expected = math::exp(-k * t);
        assert!((m[0][0] - expected).abs() < 1e-12);
    }

    #[test]
    fn linear_ode_matches_scalar_closed_form_and_sensitivity() {
        // dy/dt = -k*y, y(0) = dose; dy/dk = -t*dose*exp(-k*t).
        let k = 0.2_f64;
        let dose = 100.0;
        let t = 3.0_f64;
        let a: Mat = vec![vec![-k]];
        let da: Mat = vec![vec![-1.0]];
        let (y, sensitivity) = linear_ode_state_and_sensitivity(&a, &[da], &[dose], t);
        let expected_y = dose * math::exp(-k * t);
        let expected_dy_dk = -t * dose * math::exp(-k * t);
        assert!((y[0] - expected_y).abs() / expected_y.abs() < 1e-10);
        assert!((sensitivity[0][0] - expected_dy_dk).abs() / expected_dy_dk.abs() < 1e-8);
    }

    #[test]
    fn linear_ode_second_order_sensitivity_matches_scalar_closed_form() {
        // dy/dt = -k*y, y(0) = dose, y(t) = dose*exp(-k*t).
        // dy/dk = -t*dose*exp(-k*t); d²y/dk² = d/dk[-t*dose*exp(-k*t)] = t²*dose*exp(-k*t).
        let k = 0.2_f64;
        let dose = 100.0;
        let t = 3.0_f64;
        let a: Mat = vec![vec![-k]];
        let da: Mat = vec![vec![-1.0]];
        let d2a: Mat = vec![vec![0.0]];
        let (y, first, second) =
            linear_ode_state_and_second_order_sensitivity(&a, &[da], &[vec![d2a]], &[dose], t);
        let expected_y = dose * math::exp(-k * t);
        let expected_dy_dk = -t * dose * math::exp(-k * t);
        let expected_d2y_dk2 = t * t * dose * math::exp(-k * t);
        assert!((y[0] - expected_y).abs() / expected_y.abs() < 1e-10);
        assert!((first[0][0] - expected_dy_dk).abs() / expected_dy_dk.abs() < 1e-8);
        assert!((second[0][0][0] - expected_d2y_dk2).abs() / expected_d2y_dk2.abs() < 1e-8);
    }

    #[test]
    fn two_state_mass_conservation_holds_without_elimination() {
        // dA1/dt = -k12*A1 + k21*A2 ; dA2/dt = k12*A1 - k21*A2 (no elimination): total mass is
        // conserved exactly, an algebraic identity independent of any numerical solve.
        let k12 = 0.1_f64;
        let k21 = 0.04_f64;
        let a: Mat = vec![vec![-k12, k21], vec![k12, -k21]];
        for &t in &[0.5, 1.0, 5.0, 50.0] {
            let m = expm(&a, t);
            let x = matvec(&m, &[500.0, 0.0]);
            assert!(
                (x[0] + x[1] - 500.0).abs() < 1e-6,
                "t={t}: total={}",
                x[0] + x[1]
            );
        }
    }

    #[test]
    fn higher_order_sensitivity_matches_scalar_closed_form_to_fourth_order() {
        // dy/dt = -k*y, y(0) = dose, y(t) = dose*exp(-k*t); d^n y/dk^n = (-t)^n * dose*exp(-k*t).
        let k = 0.2_f64;
        let dose = 100.0;
        let t = 3.0_f64;
        let a: Mat = vec![vec![-k]];
        let a_derivative = |orders: &[u32]| -> Mat {
            // A(k) = -k (a 1x1 matrix, linear in k): d/dk = -1, every higher order is 0.
            match orders[0] {
                0 => vec![vec![-k]],
                1 => vec![vec![-1.0]],
                _ => vec![vec![0.0]],
            }
        };
        let blocks =
            linear_ode_state_and_higher_order_sensitivity(&a, 1, 4, &a_derivative, &[dose], t);

        let expected = dose * math::exp(-k * t);
        for order in 0..=4 {
            let idx = vec![0usize; order];
            let got = blocks[&idx][0];
            let want = (-t).powi(order as i32) * expected;
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-7,
                "order={order}: got={got} want={want}"
            );
        }
    }

    #[test]
    fn higher_order_sensitivity_agrees_with_independently_implemented_second_order_function() {
        // Cross-checks `linear_ode_state_and_higher_order_sensitivity`'s generic Leibniz-expansion
        // implementation against `linear_ode_state_and_second_order_sensitivity`'s independently
        // hand-derived block construction, on the same two-state system and parameter set both
        // `linear_ode_matches_scalar_closed_form_and_sensitivity`-style tests use elsewhere in this
        // module — two different implementations of the same mathematical quantity agreeing is
        // itself validation evidence, not merely a refactor check.
        let k12 = 0.1_f64;
        let k21 = 0.04_f64;
        let a: Mat = vec![vec![-k12, k21], vec![k12, -k21]];
        // Treat k12 (index 0) and k21 (index 1) as the two independent parameters.
        let da0: Mat = vec![vec![-1.0, 0.0], vec![1.0, 0.0]];
        let da1: Mat = vec![vec![0.0, 1.0], vec![0.0, -1.0]];
        let zero: Mat = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let a_derivative = |orders: &[u32]| -> Mat {
            match (orders[0], orders[1]) {
                (0, 0) => a.clone(),
                (1, 0) => da0.clone(),
                (0, 1) => da1.clone(),
                _ => zero.clone(), // A is linear in both k12 and k21: every higher order is 0.
            }
        };
        let y0 = [500.0, 0.0];
        let t = 2.5;

        let blocks = linear_ode_state_and_higher_order_sensitivity(&a, 2, 2, &a_derivative, &y0, t);

        let d2a: Vec<Vec<Mat>> = vec![
            vec![zero.clone(), zero.clone()],
            vec![zero.clone(), zero.clone()],
        ];
        let (expected_y, expected_first, expected_second) =
            linear_ode_state_and_second_order_sensitivity(&a, &[da0, da1], &d2a, &y0, t);

        for (component, expected_component) in expected_y.iter().enumerate() {
            let got = blocks[&Vec::new()][component];
            assert!((got - expected_component).abs() < 1e-9);
        }
        for i in 0..2 {
            for component in 0..2 {
                let got = blocks[&vec![i]][component];
                let want = expected_first[i][component];
                assert!((got - want).abs() < 1e-9, "d/dp{i}: got={got} want={want}");
            }
        }
        for i in 0..2 {
            for j in i..2 {
                for component in 0..2 {
                    let got = blocks[&vec![i, j]][component];
                    let want = expected_second[i][j][component];
                    assert!(
                        (got - want).abs() < 1e-9,
                        "d2/dp{i}dp{j}: got={got} want={want}"
                    );
                }
            }
        }
    }
}
