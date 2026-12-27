//! The minimum of a marginal written out in a test: Newton steps on central differences, damped
//! until the objective falls.

use mantra_engine::solve_cholesky;
use mantra_reference::agq::fd_gradient_hessian;

/// The minimum of `objective` from `start` and the inverse Hessian there.
pub fn minimize(
    objective: &dyn Fn(&[f64]) -> f64,
    start: &[f64],
    difference: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = start.len();
    let mut x = start.to_vec();
    let mut value = objective(&x);
    let mut damping = 0.0_f64;
    for _ in 0..80 {
        let (gradient, hessian) = fd_gradient_hessian(&objective, &x, difference);
        if let Ok(factor) = mantra_model::cholesky(&hessian) {
            let step = solve_cholesky(&factor, &gradient).unwrap();
            let decrement = 0.5 * gradient.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>();
            if decrement < 1e-6 {
                let column = |i: usize| {
                    let unit: Vec<f64> = (0..p).map(|j| f64::from(u8::from(i == j))).collect();
                    solve_cholesky(&factor, &unit).unwrap()
                };
                return (x, (0..p).map(column).collect());
            }
        }
        loop {
            assert!(damping < 1e12, "no step lowers the reference at {x:?}");
            let mut damped = hessian.clone();
            for (i, row) in damped.iter_mut().enumerate() {
                row[i] += damping;
            }
            if let Ok(factor) = mantra_model::cholesky(&damped) {
                let step = solve_cholesky(&factor, &gradient).unwrap();
                let trial: Vec<f64> = x.iter().zip(&step).map(|(x, s)| x - s).collect();
                let at = objective(&trial);
                if at < value {
                    (x, value) = (trial, at);
                    damping = if damping < 1e-3 { 0.0 } else { damping / 10.0 };
                    break;
                }
            }
            damping = (damping * 10.0).max(1e-2);
        }
    }
    panic!("the reference did not settle: {x:?} at {value}");
}
