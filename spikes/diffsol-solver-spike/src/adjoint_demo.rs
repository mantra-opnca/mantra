//! One focused, fully worked demonstration of diffsol's adjoint-sensitivity
//! API (spec dimension (d): "adjoint gradient versus forward sensitivity and
//! numerical difference"), run on the one-compartment bolus fixture.
//!
//! Scope note (stated again in `validation/solver-spike/README.md`): the
//! generic matrix-based adapter in `diffsol_adapter.rs` covers state and
//! forward-sensitivity comparison (dimensions a/c/e) for all 19 fixtures.
//! Adjoint wiring needs three additional per-problem callbacks (transpose
//! Jacobian, parameter-transpose product, and an "out" functional) plus
//! checkpointing plumbing; implementing and cross-checking it once, here,
//! for a representative single-segment fixture is treated as sufficient
//! capability evidence for this time-boxed spike rather than re-deriving
//! the same mechanism for all 12 single-segment fixtures.

use diffsol::{
    AdjointOdeSolverMethod, Context, DenseMatrix, NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder,
    OdeSolverMethod, OdeSolverState, Vector,
};

use crate::fixtures::{self, Fixture};
use crate::matrix::{self, Mat};
use crate::real::Dual;

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;
type V = NalgebraVec<f64>;

fn to_vec(v: &V) -> Vec<f64> {
    (0..v.len()).map(|i| v[i]).collect()
}

fn grad_k(d: &Dual, k: usize) -> f64 {
    d.grad.get(k).copied().unwrap_or(0.0)
}

pub struct AdjointDemoResult {
    pub cost_value: f64,
    pub adjoint_gradient: Vec<f64>,
    pub forward_chain_rule_gradient: Vec<f64>,
    pub finite_difference_gradient: Vec<f64>,
    pub error: Option<String>,
}

/// `fixture` must have exactly one segment (a whole-trajectory IVP) —
/// checked with an assertion, since the adjoint wiring below assumes it.
pub fn run_adjoint_demo(fixture: &Fixture, p: &[f64], target: &[f64]) -> AdjointDemoResult {
    assert_eq!(
        fixture.segments.len(),
        1,
        "adjoint demo requires a single-segment fixture"
    );
    let seg = &fixture.segments[0];
    let n_aug = fixture.n_state + 1;
    let n_params = p.len();
    let observed = fixture.observed_state_index;
    let times = fixture.observation_times.clone();

    let matrix_f64 = seg.matrix_f64;
    let matrix_dual = seg.matrix_dual;
    let y0 = fixtures::segment_starts_f64(fixture, p)[0].clone();

    let p_dual_full: Vec<Dual> = p
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut g = vec![0.0; n_params];
            g[i] = 1.0;
            Dual::variable(v, g)
        })
        .collect();
    let dy0_dp = fixtures::segment_starts_dual(fixture, &p_dual_full)[0].clone();

    let rhs = {
        let m = matrix_f64;
        move |x: &V, p: &V, _t: f64, y: &mut V| {
            let p_vec = to_vec(p);
            let a = m(&p_vec);
            for i in 0..n_aug {
                y[i] = (0..n_aug).map(|j| a[i][j] * x[j]).sum();
            }
        }
    };
    let jac = {
        let m = matrix_f64;
        move |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec = to_vec(p);
            let a = m(&p_vec);
            for i in 0..n_aug {
                y[i] = (0..n_aug).map(|j| a[i][j] * v[j]).sum();
            }
        }
    };
    // diffsol's adjoint ODE is F(lambda,x,t) = -f_x^T lambda - g_x^T (see
    // `diffsol::ode_equations::adjoint_equations::AdjointRhs::call_inplace`'s
    // doc comment); the callbacks below must return the *negated* transpose
    // products directly, not the plain transpose, to match that convention.
    let rhs_adjoint = {
        let m = matrix_f64;
        move |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec = to_vec(p);
            let a = m(&p_vec);
            let at: Mat<f64> = matrix::transpose(&a);
            for i in 0..n_aug {
                y[i] = -(0..n_aug).map(|j| at[i][j] * v[j]).sum::<f64>();
            }
        }
    };
    let rhs_sens_adjoint = {
        let m = matrix_dual;
        move |x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec = to_vec(p);
            let v_vec = to_vec(v);
            let p_dual: Vec<Dual> = p_vec
                .iter()
                .enumerate()
                .map(|(i, &pi)| {
                    let mut g = vec![0.0; n_params];
                    g[i] = 1.0;
                    Dual::variable(pi, g)
                })
                .collect();
            let a_dual = m(&p_dual);
            for k in 0..n_params {
                let mut acc = 0.0;
                for i in 0..n_aug {
                    for j in 0..n_aug {
                        acc += v_vec[i] * grad_k(&a_dual[i][j], k) * x[j];
                    }
                }
                y[k] = -acc;
            }
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for i in 0..y0_for_init.len() {
            y[i] = y0_for_init[i];
        }
    };
    // `correct_sg_for_init` (diffsol) does `sg -= init_sens_adjoint(...)`, so
    // this callback must return the *negated* contribution for the net
    // effect on `sg` to be the standard `+dy0/dp^T @ lambda(t0)` addition.
    let dy0_dp_for_init = dy0_dp.clone();
    let init_sens_adjoint = move |_p: &V, _t: f64, v: &V, y: &mut V| {
        let v_vec = to_vec(v);
        for k in 0..n_params {
            y[k] = -(0..n_aug)
                .map(|i| v_vec[i] * grad_k(&dy0_dp_for_init[i], k))
                .sum::<f64>();
        }
    };

    let out = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        y[0] = x[observed];
    };
    let out_jac_mul = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        y[0] = v[observed];
    };
    let out_adj_mul = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        for i in 0..n_aug {
            y[i] = if i == observed { -v[0] } else { 0.0 };
        }
    };
    let out_sens_adj = move |_x: &V, _p: &V, _t: f64, _v: &V, y: &mut V| {
        for k in 0..n_params {
            y[k] = 0.0;
        }
    };

    let result = (|| -> Result<AdjointDemoResult, String> {
        let problem = OdeBuilder::<M>::new()
            .p(p.to_vec())
            .rtol(1e-10)
            .atol(vec![1e-12; n_aug])
            .sens_rtol(1e-10)
            .sens_atol(vec![1e-12; n_aug])
            .rhs_adjoint_implicit(rhs, jac, rhs_adjoint, rhs_sens_adjoint)
            .init_adjoint(init, init_sens_adjoint, n_aug)
            .out_adjoint_implicit(out, out_jac_mul, out_adj_mul, out_sens_adj, 1)
            .build()
            .map_err(|e| format!("build failed: {e}"))?;

        let mut s = problem
            .bdf::<LS>()
            .map_err(|e| format!("bdf() failed: {e}"))?;
        let (checkpointer, forward_soln, _stop) = s
            .solve_dense_with_checkpointing(&times, None)
            .map_err(|e| format!("solve_dense_with_checkpointing failed: {e}"))?;

        let ctx = *problem.context();
        let preds: Vec<f64> = (0..times.len())
            .map(|j| forward_soln.get_index(0, j))
            .collect();
        let cost_value: f64 = preds
            .iter()
            .zip(target.iter())
            .map(|(pred, tgt)| (pred - tgt).powi(2))
            .sum();
        let mut dgdu_mat = ctx.dense_mat_zeros::<V>(1, times.len());
        for (j, (pred, tgt)) in preds.iter().zip(target.iter()).enumerate() {
            dgdu_mat.set_index(0, j, 2.0 * (pred - tgt));
        }

        let adjoint_solver = problem
            .bdf_solver_adjoint::<LS, _>(checkpointer, Some(s), Some(1))
            .map_err(|e| format!("bdf_solver_adjoint failed: {e}"))?;
        let (state, _) = adjoint_solver
            .solve_adjoint_backwards_pass(&times, &[&dgdu_mat])
            .map_err(|e| format!("solve_adjoint_backwards_pass failed: {e}"))?;
        let sg = state.into_common().sg;
        let adjoint_gradient: Vec<f64> = to_vec(&sg[0]);

        // Forward-chain-rule gradient: dJ/dp_k = sum_i 2*(pred_i-target_i)*dpred_i/dp_k,
        // using the independent closed-form oracle's exact sensitivities.
        let mut forward_chain_rule_gradient = vec![0.0; n_params];
        for (i, &t) in times.iter().enumerate() {
            let pred_dual = fixtures::observed_dual(fixture, &p_dual_full, t);
            let residual = pred_dual.value - target[i];
            for k in 0..n_params {
                forward_chain_rule_gradient[k] += 2.0 * residual * pred_dual.grad[k];
            }
        }

        // Finite-difference oracle: perturb each parameter, re-evaluate J via
        // the closed-form oracle (central difference).
        let h = 1e-5;
        let mut finite_difference_gradient = vec![0.0; n_params];
        for k in 0..n_params {
            let mut p_plus = p.to_vec();
            p_plus[k] += h;
            let mut p_minus = p.to_vec();
            p_minus[k] -= h;
            let j_plus: f64 = times
                .iter()
                .zip(target.iter())
                .map(|(&t, tgt)| (fixtures::observed_f64(fixture, &p_plus, t) - tgt).powi(2))
                .sum();
            let j_minus: f64 = times
                .iter()
                .zip(target.iter())
                .map(|(&t, tgt)| (fixtures::observed_f64(fixture, &p_minus, t) - tgt).powi(2))
                .sum();
            finite_difference_gradient[k] = (j_plus - j_minus) / (2.0 * h);
        }

        Ok(AdjointDemoResult {
            cost_value,
            adjoint_gradient,
            forward_chain_rule_gradient,
            finite_difference_gradient,
            error: None,
        })
    })();

    result.unwrap_or_else(|e| AdjointDemoResult {
        cost_value: f64::NAN,
        adjoint_gradient: Vec::new(),
        forward_chain_rule_gradient: Vec::new(),
        finite_difference_gradient: Vec::new(),
        error: Some(e),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjoint_matches_forward_chain_rule_and_finite_difference_for_bolus() {
        let fx = fixtures::fixture_one_compartment_iv_bolus();
        // Fixed synthetic target: oracle at a 5%-perturbed parameter set.
        let p_perturbed: Vec<f64> = fx.p0.iter().map(|v| v * 1.05).collect();
        let target: Vec<f64> = fx
            .observation_times
            .iter()
            .map(|&t| fixtures::observed_f64(&fx, &p_perturbed, t))
            .collect();

        let result = run_adjoint_demo(&fx, &fx.p0, &target);
        assert!(
            result.error.is_none(),
            "adjoint demo error: {:?}",
            result.error
        );

        for k in 0..fx.p0.len() {
            let adj = result.adjoint_gradient[k];
            let fwd = result.forward_chain_rule_gradient[k];
            let fd = result.finite_difference_gradient[k];
            let scale = fwd.abs().max(1.0);
            assert!(
                (adj - fwd).abs() / scale < 1e-3,
                "param {k}: adjoint={adj} forward_chain_rule={fwd}"
            );
            assert!(
                (fwd - fd).abs() / scale < 1e-2,
                "param {k}: forward_chain_rule={fwd} finite_difference={fd}"
            );
        }
    }
}
