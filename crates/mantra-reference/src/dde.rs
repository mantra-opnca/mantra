//! Independent oracles for delay differential equations with constant lags (issue #22, spike E3).
//!
//! Two references, neither sharing an algorithm with the method under test (a variable-step
//! diffsol solve driven segment by segment with a Hermite history):
//!
//! - [`LinearDelayClosedForm`]: the exact solution of `y' = b y(t) + a y(t - tau)` with a constant
//!   history `y = h` for `t < 0` and `y(0) = y0` (a jump at zero is allowed), built by the method of
//!   steps in exact polynomial arithmetic. On the `k`-th interval `[(k-1) tau, k tau]`, in the local
//!   variable `u = t - (k-1) tau`, the solution is `R_k(u) e^{b u} + c_k` with `R_k` a polynomial of
//!   degree `k - 1`: `R_k' = a R_{k-1}` and `c_k = -a c_{k-1} / b` (for `b = 0` the constant is
//!   carried in `R_0 = h` instead). [`LinearDelayProblem`] adds boluses by superposition of the
//!   fundamental solution (history 0, initial 1), which is exact for this linear equation.
//! - [`rk4_method_of_steps`]: classical fixed-step RK4 over a grid that holds every propagated
//!   breakpoint (`t_j + k tau`, to depth five) and every output time, the delayed arguments read from
//!   its own per-step cubic Hermite store (left and right data kept apart at a jump), and
//!   [`rk4_converged`], which halves the step until the Richardson estimate of the error at the
//!   outputs is below a stated tolerance.
use mantra_types::math;

/// The exact solution of `y' = b y(t) + a y(t - tau)` with `y(t) = history` for `t < 0` and
/// `y(0) = initial`, on `[0, t_end]`.
#[derive(Debug, Clone)]
pub struct LinearDelayClosedForm {
    a: f64,
    b: f64,
    tau: f64,
    history: f64,
    /// `pieces[k]` holds `R_k` in the local variable `u`, ascending powers; `pieces[0]` is the
    /// history interval.
    pieces: Vec<Vec<f64>>,
    constants: Vec<f64>,
}

fn polynomial_value(coefficients: &[f64], u: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |acc, c| acc * u + c)
}

fn polynomial_derivative(coefficients: &[f64], u: f64) -> f64 {
    coefficients
        .iter()
        .enumerate()
        .skip(1)
        .rev()
        .fold(0.0, |acc, (power, c)| acc * u + power as f64 * c)
}

impl LinearDelayClosedForm {
    pub fn new(
        a: f64,
        b: f64,
        tau: f64,
        history: f64,
        initial: f64,
        t_end: f64,
    ) -> Result<Self, String> {
        if tau.is_nan() || tau <= 0.0 || !tau.is_finite() {
            return Err(format!("the lag must be positive and finite, got {tau}"));
        }
        if t_end.is_nan() || t_end < 0.0 {
            return Err(format!("t_end must be non-negative, got {t_end}"));
        }
        let intervals = (t_end / tau).floor() as usize + 2;
        let mut pieces: Vec<Vec<f64>> = Vec::with_capacity(intervals + 1);
        let mut constants: Vec<f64> = Vec::with_capacity(intervals + 1);
        if b == 0.0 {
            pieces.push(vec![history]);
            constants.push(0.0);
        } else {
            pieces.push(Vec::new());
            constants.push(history);
        }
        let growth = math::exp(b * tau);
        for k in 1..=intervals {
            let previous = &pieces[k - 1];
            let previous_constant = constants[k - 1];
            let constant = if b == 0.0 {
                0.0
            } else {
                -a * previous_constant / b
            };
            let start = if k == 1 {
                initial - constant
            } else {
                polynomial_value(previous, tau) * growth + previous_constant - constant
            };
            let mut next = vec![0.0; previous.len() + 1];
            next[0] = start;
            for (power, c) in previous.iter().enumerate() {
                next[power + 1] = a * c / (power as f64 + 1.0);
            }
            pieces.push(next);
            constants.push(constant);
        }
        Ok(Self {
            a,
            b,
            tau,
            history,
            pieces,
            constants,
        })
    }

    fn locate(&self, t: f64) -> Result<(usize, f64), String> {
        let k = (t / self.tau).floor() as usize + 1;
        if k >= self.pieces.len() {
            return Err(format!("t = {t} lies past the closed form's horizon"));
        }
        Ok((k, t - (k as f64 - 1.0) * self.tau))
    }

    /// `y(t)`; at `t = 0` the initial value (the right limit), before it the history.
    pub fn value(&self, t: f64) -> Result<f64, String> {
        if t < 0.0 {
            return Ok(self.history);
        }
        let (k, u) = self.locate(t)?;
        Ok(polynomial_value(&self.pieces[k], u) * math::exp(self.b * u) + self.constants[k])
    }

    /// `y'(t)`, the right derivative at a breakpoint `k tau`.
    pub fn derivative(&self, t: f64) -> Result<f64, String> {
        if t < 0.0 {
            return Ok(0.0);
        }
        let (k, u) = self.locate(t)?;
        let piece = &self.pieces[k];
        Ok(
            (polynomial_derivative(piece, u) + self.b * polynomial_value(piece, u))
                * math::exp(self.b * u),
        )
    }

    /// The DDE's own right-hand side at `t` from this solution, `b y(t) + a y(t - tau)`, for a
    /// residual check.
    pub fn right_hand_side(&self, t: f64) -> Result<f64, String> {
        Ok(self.b * self.value(t)? + self.a * self.value(t - self.tau)?)
    }
}

/// `y' = b y(t) + a y(t - tau)` with a constant history, an initial value and boluses
/// `(time, amount)` at times after zero, solved exactly by superposition.
#[derive(Debug, Clone)]
pub struct LinearDelayProblem {
    pub a: f64,
    pub b: f64,
    pub tau: f64,
    pub history: f64,
    pub initial: f64,
    pub boluses: Vec<(f64, f64)>,
}

impl LinearDelayProblem {
    /// `y(t)` for every `t` in `times` (each the right limit at a bolus time).
    pub fn values(&self, times: &[f64]) -> Result<Vec<f64>, String> {
        let t_end = times.iter().copied().fold(0.0_f64, f64::max);
        let free = LinearDelayClosedForm::new(
            self.a,
            self.b,
            self.tau,
            self.history,
            self.initial,
            t_end,
        )?;
        let fundamental = LinearDelayClosedForm::new(self.a, self.b, self.tau, 0.0, 1.0, t_end)?;
        times
            .iter()
            .map(|&t| {
                let mut value = free.value(t)?;
                for &(time, amount) in &self.boluses {
                    if time <= 0.0 {
                        return Err(format!("a bolus must come after zero, got {time}"));
                    }
                    if t >= time {
                        value += amount * fundamental.value(t - time)?;
                    }
                }
                Ok(value)
            })
            .collect()
    }
}

/// `f(t, x, [x(t - tau_k)])`.
pub type DelayRhs<'a> = &'a dyn Fn(f64, &[f64], &[Vec<f64>]) -> Vec<f64>;

/// A system `x' = f(t, x(t), x(t - tau_1), ..., x(t - tau_m))` with an explicit history for the
/// RK4 oracle.
pub struct DelaySystem<'a> {
    pub dimension: usize,
    pub lags: Vec<f64>,
    pub t0: f64,
    pub initial: Vec<f64>,
    /// `x(t)` for `t < t0`.
    pub history: &'a dyn Fn(f64) -> Vec<f64>,
    pub rhs: DelayRhs<'a>,
    /// Boluses `(time, jump)` at times after `t0`.
    pub jumps: Vec<(f64, Vec<f64>)>,
}

#[derive(Debug, Clone)]
struct Rk4Segment {
    t0: f64,
    t1: f64,
    x0: Vec<f64>,
    x1: Vec<f64>,
    f0: Vec<f64>,
    f1: Vec<f64>,
}

/// One RK4 solve: its segments (one per step, left and right data kept apart), the grid's
/// breakpoints and its per-interval step counts.
#[derive(Debug, Clone)]
pub struct Rk4Solution {
    segments: Vec<Rk4Segment>,
    t0: f64,
    pub grid: Vec<f64>,
    pub step_counts: Vec<usize>,
    pub steps: usize,
}

const BREAKPOINT_DEPTH: usize = 5;
const MERGE: f64 = 1e-12;

fn oracle_grid(system: &DelaySystem<'_>, t_end: f64, outputs: &[f64]) -> Vec<f64> {
    let mut sources: Vec<f64> = vec![system.t0];
    sources.extend(system.jumps.iter().map(|(t, _)| *t));
    let mut points: Vec<f64> = sources.clone();
    let mut frontier = sources;
    for _ in 0..BREAKPOINT_DEPTH {
        let mut next = Vec::new();
        for &b in &frontier {
            for &lag in &system.lags {
                let t = b + lag;
                if t < t_end {
                    next.push(t);
                }
            }
        }
        points.extend(next.iter().copied());
        frontier = next;
    }
    points.extend(outputs.iter().copied());
    points.push(t_end);
    points.retain(|t| *t >= system.t0 && *t <= t_end);
    points.sort_by(f64::total_cmp);
    let mut grid: Vec<f64> = Vec::with_capacity(points.len());
    for t in points {
        if grid.last().is_none_or(|last| t - last > MERGE) {
            grid.push(t);
        }
    }
    grid
}

impl Rk4Solution {
    fn hermite(segment: &Rk4Segment, t: f64) -> Vec<f64> {
        let h = segment.t1 - segment.t0;
        let s = (t - segment.t0) / h;
        let h00 = (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s);
        let h10 = s * (1.0 - s) * (1.0 - s);
        let h01 = s * s * (3.0 - 2.0 * s);
        let h11 = s * s * (s - 1.0);
        (0..segment.x0.len())
            .map(|i| {
                h00 * segment.x0[i]
                    + h * h10 * segment.f0[i]
                    + h01 * segment.x1[i]
                    + h * h11 * segment.f1[i]
            })
            .collect()
    }

    /// `x(t)` from the store: before `t0` the caller's history; `right` selects the right limit at
    /// a jump.
    fn lookup(&self, history: &dyn Fn(f64) -> Vec<f64>, t: f64, right: bool) -> Vec<f64> {
        if t < self.t0 || (t == self.t0 && !right) {
            return history(t);
        }
        let index = if right {
            self.segments
                .partition_point(|s| s.t0 <= t)
                .saturating_sub(1)
        } else {
            self.segments
                .partition_point(|s| s.t1 < t)
                .min(self.segments.len() - 1)
        };
        Self::hermite(&self.segments[index], t)
    }

    /// `x(t)` after the solve, the right limit at a jump.
    pub fn value(&self, t: f64) -> Vec<f64> {
        let index = self
            .segments
            .partition_point(|s| s.t0 <= t)
            .saturating_sub(1);
        Self::hermite(&self.segments[index], t)
    }
}

/// Fixed-step RK4 over the breakpoint grid with steps no longer than `max_step` (no longer than
/// the shortest lag), or with exactly `step_counts[i]` equal steps on grid interval `i`.
pub fn rk4_method_of_steps(
    system: &DelaySystem<'_>,
    t_end: f64,
    outputs: &[f64],
    max_step: f64,
    step_counts: Option<&[usize]>,
) -> Result<Rk4Solution, String> {
    let shortest = system.lags.iter().copied().fold(f64::INFINITY, f64::min);
    if shortest.is_nan() || shortest <= 0.0 {
        return Err("every lag must be positive".into());
    }
    if max_step.is_nan() || max_step <= 0.0 || max_step > shortest {
        return Err(format!(
            "the step bound {max_step} must be positive and no longer than the shortest lag {shortest}"
        ));
    }
    let grid = oracle_grid(system, t_end, outputs);
    let counts: Vec<usize> = match step_counts {
        Some(counts) => {
            if counts.len() + 1 != grid.len() {
                return Err(format!(
                    "{} step counts for a grid of {} intervals",
                    counts.len(),
                    grid.len() - 1
                ));
            }
            counts.to_vec()
        }
        None => grid
            .windows(2)
            .map(|w| ((w[1] - w[0]) / max_step).ceil().max(1.0) as usize)
            .collect(),
    };
    let mut solution = Rk4Solution {
        segments: Vec::new(),
        t0: system.t0,
        grid: grid.clone(),
        step_counts: counts.clone(),
        steps: 0,
    };
    let mut x = system.initial.clone();
    let n = system.dimension;
    let delayed = |solution: &Rk4Solution, t: f64, right: bool| -> Vec<Vec<f64>> {
        system
            .lags
            .iter()
            .map(|lag| solution.lookup(system.history, t - lag, right))
            .collect()
    };
    for (interval, window) in grid.windows(2).enumerate() {
        let (a, b) = (window[0], window[1]);
        for (time, jump) in &system.jumps {
            if (time - a).abs() <= MERGE {
                for (xi, ji) in x.iter_mut().zip(jump) {
                    *xi += ji;
                }
            }
        }
        let m = counts[interval];
        let h = (b - a) / m as f64;
        for step in 0..m {
            let t = a + step as f64 * h;
            let t_next = if step + 1 == m { b } else { t + h };
            let h = t_next - t;
            let k1 = (system.rhs)(t, &x, &delayed(&solution, t, true));
            let stage = |k: &[f64], scale: f64| -> Vec<f64> {
                (0..n).map(|i| x[i] + scale * h * k[i]).collect()
            };
            let tm = t + 0.5 * h;
            let k2 = (system.rhs)(tm, &stage(&k1, 0.5), &delayed(&solution, tm, false));
            let k3 = (system.rhs)(tm, &stage(&k2, 0.5), &delayed(&solution, tm, false));
            let k4 = (system.rhs)(t_next, &stage(&k3, 1.0), &delayed(&solution, t_next, false));
            let x_next: Vec<f64> = (0..n)
                .map(|i| x[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
                .collect();
            // The segment's right derivative needs its own end in the store first.
            solution.segments.push(Rk4Segment {
                t0: t,
                t1: t_next,
                x0: x.clone(),
                x1: x_next.clone(),
                f0: k1.clone(),
                f1: k1.clone(),
            });
            let f1 = (system.rhs)(t_next, &x_next, &delayed(&solution, t_next, false));
            if let Some(last) = solution.segments.last_mut() {
                last.f1 = f1;
            }
            solution.steps += 1;
            x = x_next;
        }
    }
    Ok(solution)
}

/// The values at `outputs` of a converged RK4 solve: the step halved from `shortest lag / 4`
/// until the Richardson estimate `max |x_h - x_{h/2}| / 15` is at most `tolerance`.
#[derive(Debug, Clone)]
pub struct Rk4Converged {
    pub values: Vec<Vec<f64>>,
    pub error_estimate: f64,
    pub max_step: f64,
    pub step_counts: Vec<usize>,
    pub steps: usize,
    pub halvings: usize,
}

pub fn rk4_converged(
    system: &DelaySystem<'_>,
    t_end: f64,
    outputs: &[f64],
    tolerance: f64,
    max_halvings: usize,
) -> Result<Rk4Converged, String> {
    let shortest = system.lags.iter().copied().fold(f64::INFINITY, f64::min);
    let mut max_step = shortest / 4.0;
    let read = |solution: &Rk4Solution| -> Vec<Vec<f64>> {
        outputs.iter().map(|&t| solution.value(t)).collect()
    };
    let mut coarse = read(&rk4_method_of_steps(
        system, t_end, outputs, max_step, None,
    )?);
    for halving in 1..=max_halvings {
        max_step *= 0.5;
        let fine_solution = rk4_method_of_steps(system, t_end, outputs, max_step, None)?;
        let fine = read(&fine_solution);
        let estimate = coarse
            .iter()
            .flatten()
            .zip(fine.iter().flatten())
            .map(|(c, f)| (c - f).abs() / 15.0)
            .fold(0.0, f64::max);
        if estimate <= tolerance {
            return Ok(Rk4Converged {
                values: fine,
                error_estimate: estimate,
                max_step,
                step_counts: fine_solution.step_counts,
                steps: fine_solution.steps,
                halvings: halving,
            });
        }
        coarse = fine;
    }
    Err(format!(
        "the RK4 oracle did not reach {tolerance} in {max_halvings} halvings"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_matches_the_hand_steps_of_y_prime_equals_minus_y_delayed() {
        let form = LinearDelayClosedForm::new(-1.0, 0.0, 1.0, 1.0, 1.0, 5.0).unwrap();
        assert!((form.value(-0.5).unwrap() - 1.0).abs() < 1e-15);
        assert!((form.value(0.5).unwrap() - 0.5).abs() < 1e-15);
        assert!(form.value(1.0).unwrap().abs() < 1e-15);
        assert!((form.value(2.0).unwrap() + 0.5).abs() < 1e-15);
        assert!((form.value(3.0).unwrap() + 1.0 / 6.0).abs() < 1e-14);
        // y on [2, 3] is 1 - t + (t-1)^2/2 - (t-2)^3/6.
        let t = 2.4;
        let hand = 1.0 - t + (t - 1.0_f64).powi(2) / 2.0 - (t - 2.0_f64).powi(3) / 6.0;
        assert!((form.value(t).unwrap() - hand).abs() < 1e-14);
    }

    #[test]
    fn closed_form_satisfies_its_equation_with_an_exponential_term_and_a_jump() {
        let form = LinearDelayClosedForm::new(-0.4, -0.5, 1.3, 1.0, 2.5, 9.0).unwrap();
        for i in 0..40 {
            let t = 0.05 + i as f64 * 0.217;
            let residual = form.derivative(t).unwrap() - form.right_hand_side(t).unwrap();
            assert!(residual.abs() < 1e-12, "residual {residual} at {t}");
        }
        // Continuous across every breakpoint after zero.
        for k in 1..6 {
            let t = k as f64 * 1.3;
            let left = form.value(t - 1e-12).unwrap();
            let right = form.value(t).unwrap();
            assert!((left - right).abs() < 1e-10);
        }
        assert!((form.value(0.0).unwrap() - 2.5).abs() < 1e-15);
    }

    #[test]
    fn rk4_oracle_agrees_with_the_closed_form_through_a_bolus() {
        let problem = LinearDelayProblem {
            a: -0.4,
            b: -0.5,
            tau: 1.0,
            history: 1.0,
            initial: 1.0,
            boluses: vec![(0.7, 2.0)],
        };
        let outputs = [0.5, 1.5, 2.2, 3.9, 6.0];
        let exact = problem.values(&outputs).unwrap();
        let history = |_t: f64| vec![1.0];
        let rhs = |_t: f64, x: &[f64], d: &[Vec<f64>]| vec![-0.5 * x[0] - 0.4 * d[0][0]];
        let system = DelaySystem {
            dimension: 1,
            lags: vec![1.0],
            t0: 0.0,
            initial: vec![1.0],
            history: &history,
            rhs: &rhs,
            jumps: vec![(0.7, vec![2.0])],
        };
        let converged = rk4_converged(&system, 6.0, &outputs, 1e-11, 12).unwrap();
        for (value, exact) in converged.values.iter().zip(&exact) {
            assert!((value[0] - exact).abs() < 1e-10, "{} vs {exact}", value[0]);
        }
    }

    #[test]
    fn the_oracles_refuse_what_they_do_not_define() {
        // The closed form: a lag that is not positive, a negative horizon, a time past it.
        assert!(LinearDelayClosedForm::new(-1.0, 0.0, 0.0, 1.0, 1.0, 5.0)
            .unwrap_err()
            .contains("lag must be positive"));
        assert!(LinearDelayClosedForm::new(-1.0, 0.0, 1.0, 1.0, 1.0, -1.0)
            .unwrap_err()
            .contains("t_end must be non-negative"));
        let form = LinearDelayClosedForm::new(-1.0, 0.0, 1.0, 1.0, 1.0, 2.0).unwrap();
        assert!(form
            .value(50.0)
            .unwrap_err()
            .contains("past the closed form's horizon"));
        // Before zero the history is constant, so its slope is zero.
        assert_eq!(form.derivative(-0.5).unwrap(), 0.0);
        // A bolus at or before zero is the initial value, not a bolus.
        let problem = LinearDelayProblem {
            a: -0.4,
            b: -0.5,
            tau: 1.0,
            history: 1.0,
            initial: 1.0,
            boluses: vec![(0.0, 2.0)],
        };
        assert!(problem
            .values(&[1.0])
            .unwrap_err()
            .contains("a bolus must come after zero"));

        // The RK4 method of steps: a lag that is not positive, a step longer than the lag, step
        // counts that do not match the grid, and a tolerance it cannot reach.
        let history = |_t: f64| vec![1.0];
        let rhs = |_t: f64, _x: &[f64], d: &[Vec<f64>]| vec![-d[0][0]];
        let system = |lag: f64| DelaySystem {
            dimension: 1,
            lags: vec![lag],
            t0: 0.0,
            initial: vec![1.0],
            history: &history,
            rhs: &rhs,
            jumps: vec![],
        };
        let error = |r: Result<Rk4Solution, String>| r.expect_err("refused");
        assert!(
            error(rk4_method_of_steps(&system(0.0), 2.0, &[1.0], 0.1, None))
                .contains("every lag must be positive")
        );
        assert!(
            error(rk4_method_of_steps(&system(1.0), 2.0, &[1.0], 1.5, None))
                .contains("no longer than the shortest lag")
        );
        assert!(error(rk4_method_of_steps(
            &system(1.0),
            2.0,
            &[1.0],
            0.5,
            Some(&[4])
        ))
        .contains("step counts for a grid of"));
        // (RK4 is exact on this problem's polynomial pieces, so only a negative tolerance is
        // out of reach.)
        assert!(rk4_converged(&system(1.0), 2.0, &[1.5], -1.0, 1)
            .expect_err("unreached")
            .contains("did not reach"));
        // Declared step counts are taken as given: y' = -y(t - 1), y = 1 before 0, is 1 - t on
        // [0, 1], which RK4 integrates exactly at any count.
        let coarse = rk4_method_of_steps(&system(1.0), 1.0, &[0.5, 1.0], 1.0, None).unwrap();
        let counts = vec![3; coarse.step_counts.len()];
        let declared =
            rk4_method_of_steps(&system(1.0), 1.0, &[0.5, 1.0], 1.0, Some(&counts)).unwrap();
        assert_eq!(declared.step_counts, counts);
        assert!((declared.value(0.5)[0] - 0.5).abs() < 1e-14);
        assert!(declared.value(1.0)[0].abs() < 1e-14);
    }
}
