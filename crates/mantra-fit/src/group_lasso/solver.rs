//! The group LASSO's solver (issue #318): proximal Newton on a smooth objective plus
//! `lambda sum_g w_g ||gamma_g||`, in standardized coordinates `gamma = u x`. Each iteration
//! minimizes the objective's quadratic model plus the penalty by block coordinate descent (a
//! closed-form soft threshold for a one-coordinate block, an inner proximal gradient for a wider
//! one), with the Hessian's eigenvalues floored at `1e-8` of the largest, and takes the step by a
//! sufficient-decrease line search at `1e-2` that reads the objective's value alone. A block of
//! weight zero is unpenalized (a nuisance coordinate, a forced group); a block of infinite weight
//! stays at zero. The objective is anything that gives a value, a gradient and a Hessian: the
//! production population objective here ([`super::fit_group_lasso`]), a recycled bank objective
//! in `mantra-postre`.

use mantra_types::Result;

/// The penalty's layout over the coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupPenalty {
    /// Coordinate indices per block.
    pub blocks: Vec<Vec<usize>>,
    /// Each block's weight `w_g`.
    pub weights: Vec<f64>,
}

impl GroupPenalty {
    /// `lambda sum_g w_g ||gamma_g||`; a block at zero costs nothing, whatever its weight.
    pub fn value(&self, lambda: f64, gamma: &[f64]) -> f64 {
        self.blocks
            .iter()
            .zip(&self.weights)
            .map(|(block, w)| {
                let length = norm(block.iter().map(|&k| gamma[k]));
                if length == 0.0 {
                    0.0
                } else {
                    lambda * w * length
                }
            })
            .sum()
    }
}

pub fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

/// The Hessian made positive definite: eigenvalues below `1e-8` of the largest raised to it.
pub fn floored(hessian: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let system = mantra_model::eigen::symmetric_eigen(hessian)?;
    let largest = system.values.iter().copied().fold(0.0_f64, f64::max);
    let level = if largest > 0.0 { 1e-8 * largest } else { 1e-8 };
    let p = hessian.len();
    let mut out = vec![vec![0.0; p]; p];
    for (value, vector) in system.values.iter().zip(&system.vectors) {
        let value = value.max(level);
        for i in 0..p {
            for j in 0..p {
                out[i][j] += value * vector[i] * vector[j];
            }
        }
    }
    Ok(out)
}

/// The proximal Newton direction: `min_d g'd + d'Hd/2 + penalty(gamma + d)` by block coordinate
/// descent, every quantity in standardized coordinates.
pub fn newton_direction(
    gradient: &[f64],
    hessian: &[Vec<f64>],
    gamma: &[f64],
    penalty: &GroupPenalty,
    lambda: f64,
) -> Vec<f64> {
    let p = gamma.len();
    let mut d = vec![0.0; p];
    for _cycle in 0..500 {
        let mut largest_change = 0.0_f64;
        for (block, &w) in penalty.blocks.iter().zip(&penalty.weights) {
            // The block's linear term with the other blocks' directions held.
            let r: Vec<f64> = block
                .iter()
                .map(|&a| {
                    gradient[a]
                        + (0..p)
                            .filter(|b| !block.contains(b))
                            .map(|b| hessian[a][b] * d[b])
                            .sum::<f64>()
                })
                .collect();
            let x_old: Vec<f64> = block.iter().map(|&a| gamma[a] + d[a]).collect();
            let x = if block.len() == 1 {
                let a = block[0];
                let h = hessian[a][a];
                let v = gamma[a] - r[0] / h;
                let t = lambda * w / h;
                vec![v.signum() * (v.abs() - t).max(0.0)]
            } else {
                // Proximal gradient on the block, step one over a bound on its largest
                // eigenvalue (the largest absolute row sum).
                let step = block
                    .iter()
                    .map(|&a| block.iter().map(|&b| hessian[a][b].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max);
                let mut x = x_old.clone();
                for _ in 0..200 {
                    let v: Vec<f64> = (0..block.len())
                        .map(|i| {
                            let curvature: f64 = (0..block.len())
                                .map(|j| hessian[block[i]][block[j]] * (x[j] - gamma[block[j]]))
                                .sum();
                            x[i] - (curvature + r[i]) / step
                        })
                        .collect();
                    let length = norm(v.iter().copied());
                    let shrink = if length > 0.0 {
                        (1.0 - lambda * w / step / length).max(0.0)
                    } else {
                        0.0
                    };
                    let next: Vec<f64> = v.iter().map(|vi| shrink * vi).collect();
                    let moved = next
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    x = next;
                    if moved <= 1e-14 * (1.0 + norm(x.iter().copied())) {
                        break;
                    }
                }
                x
            };
            for (i, &a) in block.iter().enumerate() {
                largest_change = largest_change.max((x[i] - x_old[i]).abs());
                d[a] = x[i] - gamma[a];
            }
        }
        if largest_change <= 1e-13 * (1.0 + norm(gamma.iter().map(|g| g.abs()))) {
            break;
        }
    }
    d
}

/// One evaluation of a smooth objective.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothEvaluation {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

/// A smooth objective the solver penalizes; an error names why a point has no value.
pub trait SmoothObjective {
    fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String>;
    /// The value alone (a line search's trial).
    fn value(&self, x: &[f64]) -> std::result::Result<f64, String> {
        self.evaluate(x).map(|e| e.value)
    }
}

/// A penalized solution: the point, the smooth objective and the penalty there, and the
/// iterations taken.
#[derive(Debug, Clone, PartialEq)]
pub struct ProximalFit {
    pub x: Vec<f64>,
    pub value: f64,
    pub penalty: f64,
    pub iterations: usize,
}

/// Why a penalty has no solution.
#[derive(Debug, Clone, PartialEq)]
pub enum ProximalFailure {
    /// The start has no value.
    Start(String),
    /// No step along the direction decreased the penalized objective: where the iteration stood
    /// and the full step it could not take.
    NoStep {
        predicted: f64,
        at: Vec<f64>,
        full_step: Vec<f64>,
    },
    Unsettled(usize),
    Numerical(String),
}

impl std::fmt::Display for ProximalFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProximalFailure::Start(why) => write!(f, "the start {why}"),
            ProximalFailure::NoStep { predicted, .. } => write!(
                f,
                "no step along the proximal Newton direction decreased the penalized objective \
                 (predicted {predicted:.3e})"
            ),
            ProximalFailure::Unsettled(iterations) => write!(
                f,
                "the proximal Newton iteration did not settle in {iterations} iterations"
            ),
            ProximalFailure::Numerical(why) => write!(f, "{why}"),
        }
    }
}

/// The penalized solution at `lambda` from `start`, the penalty on `gamma_k = units_k x_k`.
pub fn proximal_newton(
    objective: &dyn SmoothObjective,
    units: &[f64],
    penalty: &GroupPenalty,
    lambda: f64,
    start: &[f64],
    max_iterations: usize,
) -> std::result::Result<ProximalFit, ProximalFailure> {
    let (fit, stop) =
        proximal_newton_traced(objective, units, penalty, lambda, start, max_iterations)?;
    match stop.no_step {
        _ if stop.settled => Ok(fit),
        Some(failure) => Err(failure),
        None => Err(ProximalFailure::Unsettled(max_iterations)),
    }
}

/// How a proximal Newton iteration ended.
#[derive(Debug, Clone, PartialEq)]
pub struct ProximalStop {
    /// The predicted decrease of the penalized objective fell within its stop; `false` where
    /// the budget ran out first, or no step decreased the penalized objective.
    pub settled: bool,
    /// The [`ProximalFailure::NoStep`] the iteration ended on, where it did.
    pub no_step: Option<ProximalFailure>,
    /// The smooth objective's gradient at the point, in `x`.
    pub gradient: Vec<f64>,
    /// The smooth value and the penalty at every point adopted, the start first.
    pub path: Vec<(f64, f64)>,
}

/// [`proximal_newton`] with its path, its last gradient, and the point it ended at where it did
/// not settle, on its budget or for want of a step (the same iteration, bit for bit).
pub fn proximal_newton_traced(
    objective: &dyn SmoothObjective,
    units: &[f64],
    penalty: &GroupPenalty,
    lambda: f64,
    start: &[f64],
    max_iterations: usize,
) -> std::result::Result<(ProximalFit, ProximalStop), ProximalFailure> {
    let p = start.len();
    let to_x = |gamma: &[f64]| -> Vec<f64> { (0..p).map(|k| gamma[k] / units[k]).collect() };
    let mut gamma: Vec<f64> = (0..p).map(|k| start[k] * units[k]).collect();
    let evaluate = |gamma: &[f64]| objective.evaluate(&to_x(gamma));
    let mut at = evaluate(&gamma).map_err(ProximalFailure::Start)?;
    let mut path = vec![(at.value, penalty.value(lambda, &gamma))];
    for iteration in 0..max_iterations {
        let gradient: Vec<f64> = (0..p).map(|k| at.gradient[k] / units[k]).collect();
        let raw: Vec<Vec<f64>> = (0..p)
            .map(|i| {
                (0..p)
                    .map(|j| at.hessian[i][j] / (units[i] * units[j]))
                    .collect()
            })
            .collect();
        let floored_hessian =
            floored(&raw).map_err(|e| ProximalFailure::Numerical(e.to_string()))?;
        let penalized = at.value + penalty.value(lambda, &gamma);
        let largest = (0..p)
            .map(|i| floored_hessian[i][i])
            .fold(0.0_f64, f64::max)
            .max(1e-8);
        // The model's curvature is the objective's own where a step along its direction
        // decreases the penalized objective. Where none does (an observed Hessian far from a
        // minimum is indefinite, and its floored directions are steps of any length: one fold of
        // 32 subjects and 40 coefficients predicted a decrease of 4.6e9 and found none), the
        // curvature is damped, `H + mu I` with `mu` a growing share of the largest diagonal
        // entry, which shortens the direction towards the proximal gradient's. A damped model
        // only proposes: a step is accepted on the objective's own decrease, and the stop reads
        // the undamped model alone.
        let mut accepted = None;
        let mut undamped = None;
        for damping in [0.0, 1e-4, 1e-2, 1.0, 1e2, 1e4] {
            let mut hessian = floored_hessian.clone();
            for (i, row) in hessian.iter_mut().enumerate() {
                row[i] += damping * largest;
            }
            let d = newton_direction(&gradient, &hessian, &gamma, penalty, lambda);
            let trial_penalty = |t: f64| {
                let x: Vec<f64> = (0..p).map(|k| gamma[k] + t * d[k]).collect();
                penalty.value(lambda, &x)
            };
            let quadratic: f64 = (0..p)
                .map(|i| {
                    gradient[i] * d[i]
                        + 0.5 * d[i] * (0..p).map(|j| hessian[i][j] * d[j]).sum::<f64>()
                })
                .sum();
            let predicted = quadratic + trial_penalty(1.0) - penalty.value(lambda, &gamma);
            if damping == 0.0 {
                if predicted > -1e-10 * (1.0 + penalized.abs()) {
                    return Ok((
                        ProximalFit {
                            x: to_x(&gamma),
                            value: at.value,
                            penalty: penalty.value(lambda, &gamma),
                            iterations: iteration,
                        },
                        ProximalStop {
                            settled: true,
                            no_step: None,
                            gradient: at.gradient,
                            path,
                        },
                    ));
                }
                undamped = Some((predicted, d.clone()));
            } else if predicted > -1e-10 * (1.0 + penalized.abs()) {
                // A damped model that predicts no decrease proposes nothing.
                continue;
            }
            // Trials read the value alone; the derivatives are formed once, at the accepted
            // point.
            let mut t = 1.0;
            for _ in 0..40 {
                let x: Vec<f64> = (0..p).map(|k| gamma[k] + t * d[k]).collect();
                if let Ok(value) = objective.value(&to_x(&x)) {
                    if value + penalty.value(lambda, &x) <= penalized + 1e-2 * t * predicted {
                        if let Ok(e) = evaluate(&x) {
                            accepted = Some((x, e));
                            break;
                        }
                    }
                }
                t *= 0.5;
            }
            if accepted.is_some() {
                break;
            }
        }
        match accepted {
            Some((x, e)) => {
                gamma = x;
                at = e;
                path.push((at.value, penalty.value(lambda, &gamma)));
            }
            None => {
                let (predicted, d) = undamped.expect("the undamped direction is formed first");
                let full: Vec<f64> = (0..p).map(|k| gamma[k] + d[k]).collect();
                let x = to_x(&gamma);
                return Ok((
                    ProximalFit {
                        x: x.clone(),
                        value: at.value,
                        penalty: penalty.value(lambda, &gamma),
                        iterations: iteration,
                    },
                    ProximalStop {
                        settled: false,
                        no_step: Some(ProximalFailure::NoStep {
                            predicted,
                            at: x,
                            full_step: to_x(&full),
                        }),
                        gradient: at.gradient,
                        path,
                    },
                ));
            }
        }
    }
    Ok((
        ProximalFit {
            x: to_x(&gamma),
            value: at.value,
            penalty: penalty.value(lambda, &gamma),
            iterations: max_iterations,
        },
        ProximalStop {
            settled: false,
            no_step: None,
            gradient: at.gradient,
            path,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Penalty with one single-column and one two-column group.
    fn layout(forced: bool) -> GroupPenalty {
        GroupPenalty {
            blocks: vec![vec![0], vec![1, 2]],
            weights: vec![if forced { 0.0 } else { 1.0 }, 2f64.sqrt()],
        }
    }

    /// Fails under: a direction read from the floored Hessian alone. The forced coordinate's
    /// term `1e6 (y^4/4 - y)` has no curvature at the start, so the floored model's step is
    /// `1e14` long and forty halvings leave it at 91, where the quartic is far above the start:
    /// no step. Damped, the direction is short enough for the search, and the fit reaches the
    /// minimum at `y = 1` with the penalized block at its soft threshold.
    #[test]
    fn a_direction_no_step_decreases_along_is_damped_rather_than_refused() {
        struct Flat;
        impl SmoothObjective for Flat {
            fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String> {
                let (y, a, b) = (x[0], x[1] - 3.0, x[2] - 4.0);
                Ok(SmoothEvaluation {
                    value: 1e6 * (y.powi(4) / 4.0 - y) + 0.5 * (a * a + b * b),
                    gradient: vec![1e6 * (y.powi(3) - 1.0), a, b],
                    hessian: vec![
                        vec![3e6 * y * y, 0.0, 0.0],
                        vec![0.0, 1.0, 0.0],
                        vec![0.0, 0.0, 1.0],
                    ],
                })
            }
        }
        let fit = proximal_newton(&Flat, &[1.0; 3], &layout(true), 1.0, &[0.0; 3], 200).unwrap();
        assert!((fit.x[0] - 1.0).abs() < 1e-6, "{:?}", fit.x);
        // The block (3, 4) of length 5 under `lambda w = sqrt(2)`.
        let shrink = 1.0 - 2f64.sqrt() / 5.0;
        assert!((fit.x[1] - 3.0 * shrink).abs() < 1e-6, "{:?}", fit.x);
        assert!((fit.x[2] - 4.0 * shrink).abs() < 1e-6, "{:?}", fit.x);
    }

    /// On a separable quadratic `f = sum (gamma - c)^2 / 2` the group LASSO's solution is the
    /// group soft threshold of `c` in closed form: the proximal Newton direction from zero must
    /// land on it in one step.
    #[test]
    fn the_newton_direction_on_a_quadratic_is_the_group_soft_threshold() {
        let c: [f64; 3] = [3.0, 1.0, -2.0];
        let identity: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| f64::from(i == j)).collect())
            .collect();
        let gradient: Vec<f64> = c.iter().map(|v| -v).collect();
        for lambda in [0.5, 1.0, 2.5, 4.0] {
            let d = newton_direction(&gradient, &identity, &[0.0; 3], &layout(false), lambda);
            let single = c[0].signum() * (c[0].abs() - lambda).max(0.0);
            let length = (c[1] * c[1] + c[2] * c[2]).sqrt();
            let shrink = (1.0 - lambda * 2f64.sqrt() / length).max(0.0);
            assert!((d[0] - single).abs() < 1e-10, "{lambda}: {d:?}");
            assert!((d[1] - shrink * c[1]).abs() < 1e-10, "{lambda}: {d:?}");
            assert!((d[2] - shrink * c[2]).abs() < 1e-10, "{lambda}: {d:?}");
        }
        // A forced group is never shrunk.
        let d = newton_direction(&gradient, &identity, &[0.0; 3], &layout(true), 10.0);
        assert!((d[0] - c[0]).abs() < 1e-10 && d[1] == 0.0 && d[2] == 0.0);
    }

    /// With correlated columns the block coordinate descent must still find the joint optimum:
    /// at the solution of `min g'd + d'Hd/2 + lambda |d_0|` (one penalized column) the
    /// unpenalized columns' gradient is zero and the penalized one's subgradient holds.
    #[test]
    fn block_coordinate_descent_reaches_the_coupled_optimum() {
        let hessian = vec![
            vec![2.0, 0.9, 0.3],
            vec![0.9, 1.5, 0.4],
            vec![0.3, 0.4, 1.0],
        ];
        let gradient = vec![-2.0, 0.5, -1.0];
        let penalty = GroupPenalty {
            blocks: vec![vec![0], vec![1], vec![2]],
            weights: vec![1.0, 0.0, 0.0],
        };
        let lambda = 0.7;
        let d = newton_direction(&gradient, &hessian, &[0.0; 3], &penalty, lambda);
        let grad: Vec<f64> = (0..3)
            .map(|i| gradient[i] + (0..3).map(|j| hessian[i][j] * d[j]).sum::<f64>())
            .collect();
        assert!(grad[1].abs() < 1e-9 && grad[2].abs() < 1e-9, "{grad:?}");
        if d[0] != 0.0 {
            assert!((grad[0] + lambda * d[0].signum()).abs() < 1e-9, "{grad:?}");
        } else {
            assert!(grad[0].abs() <= lambda + 1e-12);
        }
        assert!(d[0] != 0.0, "this case has the penalized column in");
    }

    /// An iteration with no step that decreases keeps the point it reached and says why, and is
    /// not settled. Here the first step lands where the gradient's sign is wrong.
    #[test]
    fn an_iteration_with_no_step_keeps_its_point() {
        struct Misled;
        impl SmoothObjective for Misled {
            fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String> {
                let away: f64 = x.iter().map(|v| (v - 1.0) * (v - 1.0)).sum();
                let moved = x[0] != 0.0;
                Ok(SmoothEvaluation {
                    value: 0.5 * away,
                    gradient: x
                        .iter()
                        .map(|v| if moved { -1.0 } else { v - 1.0 })
                        .collect(),
                    hessian: (0..3)
                        .map(|i| (0..3).map(|j| f64::from(u8::from(i == j))).collect())
                        .collect(),
                })
            }
        }
        let (units, start) = ([1.0; 3], [0.0; 3]);
        let penalty = layout(true);
        let (fit, stop) =
            proximal_newton_traced(&Misled, &units, &penalty, 0.0, &start, 200).unwrap();
        assert_eq!((fit.x, fit.iterations), (vec![1.0; 3], 1));
        assert!(!stop.settled);
        assert_eq!(stop.path.len(), 2);
        let refused = proximal_newton(&Misled, &units, &penalty, 0.0, &start, 200).unwrap_err();
        assert_eq!(stop.no_step, Some(refused));
    }
}
