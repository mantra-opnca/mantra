//! Issue #22, spike E1: can MANTRA run and differentiate a semi-explicit index-1 DAE,
//! `x' = f(x, z, p)`, `0 = g(x, z, p)` with `g_z` nonsingular? Research evidence only: no
//! production code changes.
//!
//! Two routes on the same problems, both driven by hand through diffsol's `OdeBuilder` closures
//! as `mantra_engine::ode` drives `generic_ode`:
//!
//! - (a) nested elimination: `z(x, p)` solved inside the right-hand side, Newton on values (warm
//!   started from the last root), then `mantra_model::equilibrium::CHORD_STEPS` chord steps
//!   `z <- z - g_z^-1 g(x, z, p)` on the caller's derivative carrier, as `equilibrium_forward`
//!   does. The reduced ODE `x' = f(x, z(x, p), p)` then runs on every existing integrator
//!   unchanged: values and forward sensitivities on BDF, ESDIRK34 and TSIT45 (`rhs_sens_implicit`
//!   with the directional passes MANTRA's `jac` and `sens` closures make), second order on the
//!   augmented `SecondOrderDual` system as `solve_ode_segment_second_order` builds it.
//! - (b) diffsol's mass-matrix solvers on the whole `[x; z]` with `M = diag(I, 0)`: BDF and
//!   ESDIRK34 (TSIT45 refuses a mass), diffsol's consistent initialization from an inconsistent
//!   `z`, its forward sensitivities (`M_p = 0`), and second order on the same augmented system
//!   with the mass repeated on every jet slot.
//!
//! The reference is `mantra_reference::dae` (three-stage Radau IIA on the whole system, mesh
//! halving, central differences on a fixed mesh) or a closed form. Writes
//! `validation/differential_classes/reports/dae.json`.
//!
//! Run: `cargo run --release -p mantra-engine --example differential_dae_spike`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use diffsol::{
    NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeEquations, OdeSolverMethod,
    OdeSolverStopReason, Vector as _,
};
use mantra_model::equilibrium::CHORD_STEPS;
use mantra_model::{DualNumber, FlatSquare, ForwardValue, SecondOrderDual};
use mantra_reference::dae as oracle;
use mantra_types::math;
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Value};

type M = NalgebraMat<f64>;
type V = NalgebraVec<f64>;
type LS = NalgebraLU<f64>;

const TOLERANCES: [f64; 4] = [1e-4, 1e-6, 1e-8, 1e-10];

/// Which forward sensitivities take part in the step-size control.
#[derive(Clone, Copy, PartialEq, Debug)]
enum SensControl {
    /// Every sensitivity (MANTRA's `SensitivityErrorControl::Included`, its default).
    Included,
    /// None (`SensitivityErrorControl::Excluded`).
    Excluded,
    /// Route (b) only: the differential states' sensitivities, the algebraic ones given an
    /// absolute tolerance of `1e10` (IDA's `suppressalg` applied to the sensitivities).
    DifferentialOnly,
}

impl SensControl {
    fn name(self) -> &'static str {
        match self {
            SensControl::Included => "included",
            SensControl::Excluded => "excluded",
            SensControl::DifferentialOnly => "differential_only",
        }
    }
}

thread_local! {
    static SENSITIVITY_ERROR_CONTROL: Cell<SensControl> = const { Cell::new(SensControl::Included) };
}

fn sensitivity_error_control() -> SensControl {
    SENSITIVITY_ERROR_CONTROL.with(Cell::get)
}

/// Runs `f` under `control`, restoring the default after.
fn under<T>(control: SensControl, f: impl FnOnce() -> T) -> T {
    SENSITIVITY_ERROR_CONTROL.with(|c| c.set(control));
    let out = f();
    SENSITIVITY_ERROR_CONTROL.with(|c| c.set(SensControl::Included));
    out
}
const STEP_BUDGET: usize = 200_000;

// ---------------------------------------------------------------------------------------------
// Problems
// ---------------------------------------------------------------------------------------------

trait Problem: Clone + 'static {
    fn name(&self) -> &'static str;
    fn nx(&self) -> usize;
    fn nz(&self) -> usize;
    fn parameters(&self) -> Vec<f64>;
    fn parameter_names(&self) -> Vec<&'static str>;
    fn x0(&self) -> Vec<f64>;
    /// An inconsistent algebraic start (route (b) is asked to make it consistent; route (a)
    /// starts its first Newton solve there).
    fn z_guess(&self) -> Vec<f64>;
    fn times(&self) -> Vec<f64>;
    /// `atol = rtol * scale`, `x` then `z`.
    fn scale(&self) -> Vec<f64>;
    fn f<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], d: usize) -> Vec<T>;
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], d: usize) -> Vec<T>;
}

fn k<T: DualNumber>(value: f64, d: usize) -> T {
    T::constant(value, d)
}

/// `x' = -a x + b z`, `0 = e z - c x - d`: the closed-form linear DAE.
#[derive(Clone)]
struct Linear {
    p: [f64; 5],
}

impl Problem for Linear {
    fn name(&self) -> &'static str {
        "linear"
    }
    fn nx(&self) -> usize {
        1
    }
    fn nz(&self) -> usize {
        1
    }
    fn parameters(&self) -> Vec<f64> {
        self.p.to_vec()
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["a", "b", "c", "d", "e"]
    }
    fn x0(&self) -> Vec<f64> {
        vec![1.0]
    }
    fn z_guess(&self) -> Vec<f64> {
        vec![0.0]
    }
    fn times(&self) -> Vec<f64> {
        vec![0.5, 1.0, 2.0, 5.0, 10.0]
    }
    fn scale(&self) -> Vec<f64> {
        vec![1.0, 1.0]
    }
    fn f<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], _d: usize) -> Vec<T> {
        vec![p[1].multiply(&z[0]).subtract(&p[0].multiply(&x[0]))]
    }
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], _d: usize) -> Vec<T> {
        vec![p[4]
            .multiply(&z[0])
            .subtract(&p[2].multiply(&x[0]))
            .subtract(&p[3])]
    }
}

/// Robertson's kinetics as an index-1 DAE, rate constants on the log chart.
#[derive(Clone)]
struct Robertson;

impl Problem for Robertson {
    fn name(&self) -> &'static str {
        "robertson"
    }
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn parameters(&self) -> Vec<f64> {
        vec![math::ln(0.04), math::ln(3e7), math::ln(1e4)]
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["ln_k1", "ln_k2", "ln_k3"]
    }
    fn x0(&self) -> Vec<f64> {
        vec![1.0, 0.0]
    }
    fn z_guess(&self) -> Vec<f64> {
        vec![0.5]
    }
    fn times(&self) -> Vec<f64> {
        vec![0.4, 4.0, 40.0, 400.0, 4e3, 4e4, 4e5]
    }
    fn scale(&self) -> Vec<f64> {
        vec![1.0, 1e-6, 1.0]
    }
    fn f<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], _d: usize) -> Vec<T> {
        let (k1, k2, k3) = (p[0].exp(), p[1].exp(), p[2].exp());
        let a = k1.multiply(&x[0]);
        let b = k3.multiply(&x[1]).multiply(&z[0]);
        let c = k2.multiply(&x[1]).multiply(&x[1]);
        vec![b.subtract(&a), a.subtract(&b).subtract(&c)]
    }
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], _p: &[T], d: usize) -> Vec<T> {
        vec![x[0].add(&x[1]).add(&z[0]).subtract(&k(1.0, d))]
    }
}

/// Target-mediated disposition under rapid binding (quasi-equilibrium): total drug and total
/// receptor are states, the free drug is algebraic, `C + R_tot C / (K_D + C) = C_tot`.
#[derive(Clone)]
struct Tmdd;

const TMDD_KSYN: f64 = 0.4;
const TMDD_KDEG: f64 = 0.2;

impl Problem for Tmdd {
    fn name(&self) -> &'static str {
        "tmdd_quasi_equilibrium"
    }
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn parameters(&self) -> Vec<f64> {
        vec![0.1, 0.03, 1.0]
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["kel", "kint", "KD"]
    }
    fn x0(&self) -> Vec<f64> {
        vec![20.0, TMDD_KSYN / TMDD_KDEG]
    }
    fn z_guess(&self) -> Vec<f64> {
        vec![0.0]
    }
    fn times(&self) -> Vec<f64> {
        vec![1.0, 6.0, 24.0, 72.0, 168.0, 336.0]
    }
    fn scale(&self) -> Vec<f64> {
        vec![0.01, 0.01, 0.01]
    }
    fn f<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], d: usize) -> Vec<T> {
        let rc = x[1].multiply(&z[0]).divide(&p[2].add(&z[0]));
        let ctot = k::<T>(0.0, d)
            .subtract(&p[0].multiply(&z[0]))
            .subtract(&p[1].multiply(&rc));
        let rtot = k::<T>(TMDD_KSYN, d)
            .subtract(&x[1].scale(TMDD_KDEG))
            .subtract(&p[1].subtract(&k(TMDD_KDEG, d)).multiply(&rc));
        vec![ctot, rtot]
    }
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], _d: usize) -> Vec<T> {
        let rc = x[1].multiply(&z[0]).divide(&p[2].add(&z[0]));
        vec![z[0].add(&rc).subtract(&x[0])]
    }
}

/// A trajectory driven into a fold of `g`: `x' = r`, `0 = z^3 - 3 z + x`, on the upper branch
/// `z = 2 cos(acos(-x/2)/3)`, where `g_z = 3 z^2 - 3` vanishes at `x = 2`.
#[derive(Clone)]
struct Fold;

const FOLD_X0: f64 = -1.9;

impl Problem for Fold {
    fn name(&self) -> &'static str {
        "fold"
    }
    fn nx(&self) -> usize {
        1
    }
    fn nz(&self) -> usize {
        1
    }
    fn parameters(&self) -> Vec<f64> {
        vec![1.0]
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["r"]
    }
    fn x0(&self) -> Vec<f64> {
        vec![FOLD_X0]
    }
    fn z_guess(&self) -> Vec<f64> {
        vec![1.5]
    }
    fn times(&self) -> Vec<f64> {
        // `2 - x` = 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, then past the fold.
        vec![3.8, 3.89, 3.899, 3.8999, 3.899999, 3.95]
    }
    fn scale(&self) -> Vec<f64> {
        vec![1.0, 1.0]
    }
    fn f<T: DualNumber>(&self, _x: &[T], _z: &[T], p: &[T], _d: usize) -> Vec<T> {
        vec![p[0].clone()]
    }
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], _p: &[T], _d: usize) -> Vec<T> {
        let z3 = z[0].multiply(&z[0]).multiply(&z[0]);
        vec![z3.subtract(&z[0].scale(3.0)).add(&x[0])]
    }
}

fn fold_upper_branch(x: f64) -> Option<f64> {
    (x.abs() <= 2.0).then(|| 2.0 * math::cos(math::acos(-x / 2.0) / 3.0))
}

// The oracle's own plain-f64 statements of the same models.

struct RobertsonOracle;
impl oracle::SemiExplicitDae for RobertsonOracle {
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn f(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        let (k1, k2, k3) = (math::exp(p[0]), math::exp(p[1]), math::exp(p[2]));
        out[0] = -k1 * x[0] + k3 * x[1] * z[0];
        out[1] = k1 * x[0] - k3 * x[1] * z[0] - k2 * x[1] * x[1];
    }
    fn g(&self, _p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = x[0] + x[1] + z[0] - 1.0;
    }
    /// `y3` is resolved by a constraint of order-one terms, so only to about `1e-16` absolute.
    fn scale(&self) -> Vec<f64> {
        vec![1e-12, 1e-14, 1e-2]
    }
}

struct TmddOracle;
impl oracle::SemiExplicitDae for TmddOracle {
    fn nx(&self) -> usize {
        2
    }
    fn nz(&self) -> usize {
        1
    }
    fn f(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        let rc = x[1] * z[0] / (p[2] + z[0]);
        out[0] = -p[0] * z[0] - p[1] * rc;
        out[1] = TMDD_KSYN - TMDD_KDEG * x[1] - (p[1] - TMDD_KDEG) * rc;
    }
    fn g(&self, p: &[f64], _t: f64, x: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = z[0] + x[1] * z[0] / (p[2] + z[0]) - x[0];
    }
    /// The free drug is resolved against a total of order 20, so only to about `1e-15` absolute.
    fn scale(&self) -> Vec<f64> {
        vec![1e-12, 1e-12, 1e-1]
    }
}

// ---------------------------------------------------------------------------------------------
// The reference: values, first and second derivatives at every output time
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Reference {
    /// `[time][state]`, `x` then `z`.
    values: Vec<Vec<f64>>,
    /// `[time][state][parameter]`.
    gradient: Vec<Vec<Vec<f64>>>,
    /// `[time][state][i][j]`.
    hessian: Vec<Vec<Vec<Vec<f64>>>>,
    /// How far the reference derivatives can be trusted: the largest change between central
    /// differences at step `h` and `2h`, relative to each quantity's largest entry (zero for a
    /// closed form).
    gradient_resolution: f64,
    hessian_resolution: f64,
    oracle_error: f64,
    oracle_steps: usize,
    source: &'static str,
    /// The consistent algebraic start at time zero.
    values_at_zero: Vec<f64>,
}

fn linear_reference(problem: &Linear) -> Reference {
    let mut values = Vec::new();
    let mut gradient = Vec::new();
    let mut hessian = Vec::new();
    for t in problem.times() {
        let (x, z) = oracle::linear_closed_form(&problem.p, problem.x0()[0], t);
        values.push(vec![x.value, z.value]);
        gradient.push(vec![x.gradient.clone(), z.gradient.clone()]);
        hessian.push(vec![x.hessian.clone(), z.hessian.clone()]);
    }
    Reference {
        values,
        gradient,
        hessian,
        gradient_resolution: 0.0,
        hessian_resolution: 0.0,
        oracle_error: 0.0,
        oracle_steps: 0,
        source: "closed form (mantra_reference::dae::linear_closed_form)",
        values_at_zero: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn oracle_reference<P: Problem, D: oracle::SemiExplicitDae>(
    problem: &P,
    dae: &D,
    grading: f64,
    initial_steps: usize,
    first_step: f64,
    second_step: f64,
    relative_steps: bool,
) -> Reference {
    let p = problem.parameters();
    let times = problem.times();
    let x0 = problem.x0();
    let z0_of = |q: &[f64]| {
        oracle::consistent_start(dae, q, 0.0, &x0, &problem.z_guess()).expect("oracle start")
    };
    let solved = oracle::solve(
        dae,
        &p,
        &x0,
        &z0_of(&p),
        &times,
        grading,
        initial_steps,
        1e-11,
        1 << 16,
    )
    .expect("oracle");
    let steps = solved[0].steps;
    let oracle_error = solved.iter().map(|s| s.estimated_error).fold(0.0, f64::max);
    let at = |q: &[f64]| -> Vec<Vec<f64>> {
        oracle::solve_fixed(dae, q, &x0, &z0_of(q), &times, grading, steps)
            .expect("oracle at a shifted point")
            .into_iter()
            .map(|(x, z)| x.into_iter().chain(z).collect())
            .collect()
    };
    let base = at(&p);
    let np = p.len();
    let ns = problem.nx() + problem.nz();
    let nt = times.len();
    let step = |j: usize, h: f64| if relative_steps { h * p[j].abs() } else { h };
    let shifted = |shifts: &[(usize, f64)]| {
        let mut q = p.clone();
        for (j, s) in shifts {
            q[*j] += s;
        }
        at(&q)
    };
    let gradient_at = |h: f64| -> Vec<Vec<Vec<f64>>> {
        let columns: Vec<_> = (0..np)
            .map(|j| {
                let hj = step(j, h);
                (shifted(&[(j, hj)]), shifted(&[(j, -hj)]), hj)
            })
            .collect();
        (0..nt)
            .map(|t| {
                (0..ns)
                    .map(|s| {
                        columns
                            .iter()
                            .map(|(up, down, hj)| (up[t][s] - down[t][s]) / (2.0 * hj))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    };
    // A symmetric fill of a [time][state][i][j] tensor: indices are the clearer form here.
    #[allow(clippy::needless_range_loop)]
    let hessian_at = |h: f64| -> Vec<Vec<Vec<Vec<f64>>>> {
        let mut out = vec![vec![vec![vec![0.0; np]; np]; ns]; nt];
        for i in 0..np {
            for j in i..np {
                let (hi, hj) = (step(i, h), step(j, h));
                if i == j {
                    let (up, down) = (shifted(&[(i, hi)]), shifted(&[(i, -hi)]));
                    for t in 0..nt {
                        for s in 0..ns {
                            out[t][s][i][i] =
                                (up[t][s] - 2.0 * base[t][s] + down[t][s]) / (hi * hi);
                        }
                    }
                } else {
                    let pp = shifted(&[(i, hi), (j, hj)]);
                    let pm = shifted(&[(i, hi), (j, -hj)]);
                    let mp = shifted(&[(i, -hi), (j, hj)]);
                    let mm = shifted(&[(i, -hi), (j, -hj)]);
                    for t in 0..nt {
                        for s in 0..ns {
                            let v = (pp[t][s] - pm[t][s] - mp[t][s] + mm[t][s]) / (4.0 * hi * hj);
                            out[t][s][i][j] = v;
                            out[t][s][j][i] = v;
                        }
                    }
                }
            }
        }
        out
    };
    let gradient = gradient_at(first_step);
    let gradient_coarse = gradient_at(2.0 * first_step);
    let hessian = hessian_at(second_step);
    let hessian_coarse = hessian_at(2.0 * second_step);
    let resolution = |fine: Vec<f64>, coarse: Vec<f64>, states: usize, per_state: usize| {
        // Largest change relative to each state's largest entry.
        let mut worst: f64 = 0.0;
        for s in 0..states {
            let entries: Vec<(f64, f64)> = fine
                .iter()
                .zip(&coarse)
                .enumerate()
                .filter(|(k, _)| (k / per_state) % states == s)
                .map(|(_, (a, b))| (*a, *b))
                .collect();
            let peak = entries.iter().map(|(a, _)| a.abs()).fold(0.0, f64::max);
            for (a, b) in entries {
                if peak > 0.0 {
                    worst = worst.max((a - b).abs() / peak);
                }
            }
        }
        worst
    };
    let flat3 = |g: &Vec<Vec<Vec<f64>>>| g.iter().flatten().flatten().copied().collect::<Vec<_>>();
    let flat4 = |g: &Vec<Vec<Vec<Vec<f64>>>>| {
        g.iter()
            .flatten()
            .flatten()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
    };
    Reference {
        values: solved
            .iter()
            .map(|s| s.x.iter().chain(&s.z).copied().collect())
            .collect(),
        gradient_resolution: resolution(flat3(&gradient), flat3(&gradient_coarse), ns, np),
        hessian_resolution: resolution(flat4(&hessian), flat4(&hessian_coarse), ns, np * np),
        gradient,
        hessian,
        oracle_error,
        oracle_steps: steps,
        source: "mantra_reference::dae Radau IIA (mesh halving to 1e-11), central differences on \
                 its fixed mesh",
        values_at_zero: Vec::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Route (a): nested elimination
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Counters {
    rhs: Cell<usize>,
    jac: Cell<usize>,
    sens: Cell<usize>,
    mass: Cell<usize>,
    g_evaluations: Cell<usize>,
    newton_solves: Cell<usize>,
    newton_iterations: Cell<usize>,
    /// The most Newton iterations one root took (the consistent start excluded).
    largest_newton_iterations: Cell<usize>,
    chord_passes: Cell<usize>,
    /// The smallest relative pivot of `g_z` met at a root, `1 / (|g_z^-1|_1 |[g_x g_z]|_1)`:
    /// zero where `g_z` is singular, in the units of the constraint itself.
    smallest_relative_pivot: Cell<f64>,
    /// The largest move of a root from the warm start it was found from,
    /// `max_i |z_i - z0_i| / (|z0_i| + scale_i)`.
    largest_root_jump: Cell<f64>,
    failures: RefCell<Vec<String>>,
}

impl Counters {
    fn bump(cell: &Cell<usize>) {
        cell.set(cell.get() + 1);
    }

    fn fail(&self, message: String) {
        let mut failures = self.failures.borrow_mut();
        if failures.len() < 5 && !failures.contains(&message) {
            failures.push(message);
        }
    }

    fn report(&self) -> Value {
        json!({
            "rhs_calls": self.rhs.get(),
            "jac_calls": self.jac.get(),
            "sens_calls": self.sens.get(),
            "mass_calls": self.mass.get(),
            "g_evaluations": self.g_evaluations.get(),
            "newton_solves": self.newton_solves.get(),
            "newton_iterations": self.newton_iterations.get(),
            "largest_newton_iterations_per_root": self.largest_newton_iterations.get(),
            "chord_passes": self.chord_passes.get(),
            // Route (a) only: route (b) never solves g alone.
            "smallest_relative_g_z_pivot": if self.newton_solves.get() > 0 {
                finite_or_null(self.smallest_relative_pivot.get())
            } else {
                Value::Null
            },
            "largest_root_jump": if self.newton_solves.get() > 0 {
                json!(self.largest_root_jump.get())
            } else {
                Value::Null
            },
            "failures": *self.failures.borrow(),
        })
    }
}

fn finite_or_null(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

struct Elimination<P: Problem> {
    problem: P,
    cache: RefCell<Vec<f64>>,
    /// Whether `cache` holds a root (false before the consistent start).
    cache_is_root: Cell<bool>,
    /// Whether roots count toward the jump and iteration counters: false for the elimination
    /// at the output times after the solve, which starts from the final root.
    along_path: Cell<bool>,
    counters: Counters,
}

impl<P: Problem> Elimination<P> {
    fn new(problem: P) -> Self {
        let cache = RefCell::new(problem.z_guess());
        let counters = Counters::default();
        counters.smallest_relative_pivot.set(f64::INFINITY);
        Self {
            problem,
            cache,
            cache_is_root: Cell::new(false),
            along_path: Cell::new(true),
            counters,
        }
    }

    /// `g` and `g_z` on values at `(x, z, p)`.
    fn g_and_jacobian(&self, x: &[f64], z: &[f64], p: &[f64]) -> (Vec<f64>, DMatrix<f64>) {
        let nz = z.len();
        let xs: Vec<ForwardValue> = x.iter().map(|v| ForwardValue::constant(*v, nz)).collect();
        let ps: Vec<ForwardValue> = p.iter().map(|v| ForwardValue::constant(*v, nz)).collect();
        let zs: Vec<ForwardValue> = z
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut d = vec![0.0; nz];
                d[i] = 1.0;
                ForwardValue {
                    value: *v,
                    derivatives: d,
                }
            })
            .collect();
        Counters::bump(&self.counters.g_evaluations);
        let g = self.problem.g(&xs, &zs, &ps, nz);
        let values = g.iter().map(|v| v.value).collect();
        let jacobian = DMatrix::from_fn(nz, nz, |i, j| g[i].derivatives[j]);
        (values, jacobian)
    }

    /// Newton on values from the last root; the root and `g_z^-1` there.
    fn root(&self, x: &[f64], p: &[f64]) -> Result<(Vec<f64>, DMatrix<f64>), String> {
        Counters::bump(&self.counters.newton_solves);
        let scale = self.problem.scale()[self.problem.nx()..].to_vec();
        let mut z = self.cache.borrow().clone();
        let warm = z.clone();
        let mut converged = false;
        let mut iterations = 0;
        for _ in 0..50 {
            let (g, jacobian) = self.g_and_jacobian(x, &z, p);
            if g.iter().any(|v| !v.is_finite()) {
                return Err("g is not finite at the trial point".into());
            }
            if g.iter().all(|v| *v == 0.0) {
                converged = true;
                break;
            }
            let Some(step) = jacobian.lu().solve(&DVector::from_vec(g)) else {
                return Err("g_z is singular: no Newton step for the algebraic variables".into());
            };
            Counters::bump(&self.counters.newton_iterations);
            iterations += 1;
            let mut small = true;
            for (i, s) in step.iter().enumerate() {
                z[i] -= s;
                if s.abs() > 1e-13 * (z[i].abs() + 1e-6 * scale[i]) {
                    small = false;
                }
            }
            if small {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("Newton on the algebraic variables did not converge in 50 steps".into());
        }
        let (_, jacobian) = self.g_and_jacobian(x, &z, p);
        let Some(inverse) = jacobian.clone().try_inverse() else {
            return Err("g_z is singular at the root".into());
        };
        // `[g_x g_z]` at the root, for the pivot's own scale.
        let (nx, nz) = (x.len(), z.len());
        let d = nx + nz;
        let seed = |values: &[f64], offset: usize| -> Vec<ForwardValue> {
            values
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let mut g = vec![0.0; d];
                    g[offset + i] = 1.0;
                    ForwardValue {
                        value: *v,
                        derivatives: g,
                    }
                })
                .collect()
        };
        let full_row = self
            .problem
            .g(&seed(x, 0), &seed(&z, nx), &constants(p, d), d);
        let row_norm = (0..d)
            .map(|j| full_row.iter().map(|r| r.derivatives[j].abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let pivot = 1.0 / (inverse.abs().column_sum().max() * row_norm);
        if pivot < self.counters.smallest_relative_pivot.get() {
            self.counters.smallest_relative_pivot.set(pivot);
        }
        let jump = z
            .iter()
            .zip(&warm)
            .zip(&scale)
            .map(|((a, b), s)| (a - b).abs() / (b.abs() + s))
            .fold(0.0, f64::max);
        // The consistent start's move from the guess is not a jump between roots.
        if self.cache_is_root.get() && self.along_path.get() {
            if jump > self.counters.largest_root_jump.get() {
                self.counters.largest_root_jump.set(jump);
            }
            if iterations > self.counters.largest_newton_iterations.get() {
                self.counters.largest_newton_iterations.set(iterations);
            }
        }
        *self.cache.borrow_mut() = z.clone();
        self.cache_is_root.set(true);
        Ok((z, inverse))
    }

    /// `z(x, p)` on the caller's carrier: the root on values, then chord steps.
    fn z_carrier<T: DualNumber>(&self, x: &[T], p: &[T], d: usize) -> Result<Vec<T>, String> {
        let xv: Vec<f64> = x.iter().map(DualNumber::value).collect();
        let pv: Vec<f64> = p.iter().map(DualNumber::value).collect();
        let (root, inverse) = self.root(&xv, &pv)?;
        let mut z: Vec<T> = root.iter().map(|v| T::constant(*v, d)).collect();
        if !x.iter().chain(p).any(DualNumber::has_derivatives) {
            return Ok(z);
        }
        let nz = z.len();
        for _ in 0..CHORD_STEPS {
            Counters::bump(&self.counters.chord_passes);
            Counters::bump(&self.counters.g_evaluations);
            let r = self.problem.g(x, &z, p, d);
            z = (0..nz)
                .map(|i| {
                    let mut correction = T::constant(0.0, d);
                    for (k, rk) in r.iter().enumerate() {
                        let a = inverse[(i, k)];
                        if a != 0.0 {
                            correction = correction.add(&rk.scale(a));
                        }
                    }
                    z[i].subtract(&correction)
                })
                .collect();
        }
        Ok(z)
    }

    fn rhs<T: DualNumber>(&self, x: &[T], p: &[T], d: usize) -> Result<(Vec<T>, Vec<T>), String> {
        let z = self.z_carrier(x, p, d)?;
        Ok((self.problem.f(x, &z, p, d), z))
    }
}

fn read(v: &V) -> Vec<f64> {
    (0..v.len()).map(|i| v.get_index(i)).collect()
}

fn constants(values: &[f64], d: usize) -> Vec<ForwardValue> {
    values
        .iter()
        .map(|v| ForwardValue::constant(*v, d))
        .collect()
}

fn directional(values: &[f64], direction: &[f64]) -> Vec<ForwardValue> {
    values
        .iter()
        .zip(direction)
        .map(|(v, d)| ForwardValue {
            value: *v,
            derivatives: vec![*d],
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Method {
    Bdf,
    Esdirk34,
    Tsit45,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::Bdf => "bdf",
            Method::Esdirk34 => "esdirk34",
            Method::Tsit45 => "tsit45",
        }
    }
}

/// One solve's outputs at every output time: the solver's state and its sensitivities.
struct Solved {
    states: Vec<Vec<f64>>,
    sensitivities: Vec<Vec<Vec<f64>>>,
    initial_state: Vec<f64>,
    steps: usize,
    statistics: Value,
}

fn drive<'a, Eqn, S>(solver: &mut S, times: &[f64], budget: usize) -> Result<Solved, String>
where
    Eqn: OdeEquations<T = f64, V = V> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let initial_state = read(solver.state().y);
    let mut states = Vec::new();
    let mut sensitivities = Vec::new();
    let mut steps = 0;
    for &t in times {
        solver
            .set_stop_time(t)
            .map_err(|e| format!("set_stop_time({t}): {e}"))?;
        loop {
            match solver.step() {
                Ok(OdeSolverStopReason::TstopReached) => break,
                Ok(_) => {
                    steps += 1;
                    if steps >= budget {
                        return Err(format!(
                            "step budget of {budget} spent at t = {:e}",
                            solver.state().t
                        ));
                    }
                }
                Err(e) => return Err(format!("{e} at t = {:e}", solver.state().t)),
            }
        }
        let state = solver.state();
        if (state.t - t).abs() > 1e-12 * t.abs().max(1.0) {
            return Err(format!("stopped at {} instead of {t}", state.t));
        }
        states.push(read(state.y));
        sensitivities.push(state.s.iter().map(read).collect());
    }
    Ok(Solved {
        states,
        sensitivities,
        initial_state,
        steps,
        statistics: Value::Null,
    })
}

fn statistics(s: &diffsol::ode_solver::OdeSolverStatistics) -> Value {
    json!({
        "steps": s.number_of_steps,
        "error_test_failures": s.number_of_error_test_failures,
        "nonlinear_iterations": s.number_of_nonlinear_solver_iterations,
        "nonlinear_failures": s.number_of_nonlinear_solver_fails,
        "linear_solver_setups": s.number_of_linear_solver_setups,
    })
}

/// Builds the solver for `method` on `$problem` (with or without sensitivities), drives it and
/// records its statistics.
macro_rules! run_method {
    (values $problem:expr, $times:expr) => {{
        let problem = &$problem;
        let times: &[f64] = $times;
        let result: Result<Solved, String> = problem
            .bdf::<LS>()
            .map_err(|e| format!("setup: {e}"))
            .and_then(|mut s| {
                let mut out = drive(&mut s, times, STEP_BUDGET)?;
                out.statistics = statistics(s.get_statistics());
                Ok(out)
            });
        result
    }};
    ($problem:expr, $method:expr, $sens:expr, $times:expr) => {{
        let problem = &$problem;
        let times: &[f64] = $times;
        let result: Result<Solved, String> = match ($method, $sens) {
            (Method::Bdf, false) => problem
                .bdf::<LS>()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
            (Method::Bdf, true) => problem
                .bdf_sens::<LS>()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
            (Method::Esdirk34, false) => problem
                .esdirk34::<LS>()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
            (Method::Esdirk34, true) => problem
                .esdirk34_sens::<LS>()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
            (Method::Tsit45, false) => problem
                .tsit45()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
            (Method::Tsit45, true) => problem
                .tsit45_sens()
                .map_err(|e| format!("setup: {e}"))
                .and_then(|mut s| {
                    let mut out = drive(&mut s, times, STEP_BUDGET)?;
                    out.statistics = statistics(s.get_statistics());
                    Ok(out)
                }),
        };
        result
    }};
}

/// What one route's run gave at every output time: `x` then `z`, their gradients and (second
/// order) Hessians.
struct RouteOutput {
    values: Vec<Vec<f64>>,
    gradient: Option<Vec<Vec<Vec<f64>>>>,
    hessian: Option<Vec<Vec<Vec<Vec<f64>>>>>,
    /// The algebraic start the solver began from (after any consistent initialization).
    initial_z: Vec<f64>,
    steps: usize,
    statistics: Value,
}

/// Route (a), values and (with `sens`) first derivatives, on `method`.
fn route_a_first<P: Problem>(
    problem: &P,
    method: Method,
    rtol: f64,
    sens: bool,
) -> (Result<RouteOutput, String>, Value, f64) {
    let elimination = Rc::new(Elimination::new(problem.clone()));
    let (nx, np) = (problem.nx(), problem.parameters().len());
    let started = Instant::now();
    let rhs = {
        let e = elimination.clone();
        move |x: &V, p: &V, _t: f64, y: &mut V| {
            Counters::bump(&e.counters.rhs);
            match e.rhs(&constants(&read(x), 0), &constants(&read(p), 0), 0) {
                Ok((f, _)) => (0..f.len()).for_each(|i| y[i] = f[i].value),
                Err(message) => {
                    e.counters.fail(message);
                    (0..y.len()).for_each(|i| y[i] = f64::NAN);
                }
            }
        }
    };
    let jac = {
        let e = elimination.clone();
        move |x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            Counters::bump(&e.counters.jac);
            match e.rhs(&directional(&read(x), &read(v)), &constants(&read(p), 1), 1) {
                Ok((f, _)) => (0..f.len()).for_each(|i| y[i] = f[i].derivatives[0]),
                Err(message) => {
                    e.counters.fail(message);
                    (0..y.len()).for_each(|i| y[i] = f64::NAN);
                }
            }
        }
    };
    let sensitivity = {
        let e = elimination.clone();
        move |x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            Counters::bump(&e.counters.sens);
            match e.rhs(&constants(&read(x), 1), &directional(&read(p), &read(v)), 1) {
                Ok((f, _)) => (0..f.len()).for_each(|i| y[i] = f[i].derivatives[0]),
                Err(message) => {
                    e.counters.fail(message);
                    (0..y.len()).for_each(|i| y[i] = f64::NAN);
                }
            }
        }
    };
    let x0 = problem.x0();
    let init = move |_p: &V, _t: f64, y: &mut V| (0..x0.len()).for_each(|i| y[i] = x0[i]);
    let init_sens = |_p: &V, _t: f64, _v: &V, y: &mut V| (0..y.len()).for_each(|i| y[i] = 0.0);
    let atol: Vec<f64> = problem.scale()[..nx].iter().map(|s| rtol * s).collect();
    let built = OdeBuilder::<M>::new()
        .p(problem.parameters())
        .rtol(rtol)
        .atol(atol.clone())
        .sens_rtol(rtol)
        .sens_atol(atol);
    let built = if sensitivity_error_control() == SensControl::Excluded {
        built.turn_off_sensitivities_error_control()
    } else {
        built
    }
    .rhs_sens_implicit(rhs, jac, sensitivity)
    .init_sens(init, init_sens, nx)
    .build();
    let result = built
        .map_err(|e| format!("build: {e}"))
        .and_then(|ode| run_method!(ode, method, sens, &problem.times()))
        .and_then(|solved| {
            // `z` and its first derivatives at each output time, from the solver's `x` and
            // sensitivities, by the same elimination.
            let p = problem.parameters();
            elimination.along_path.set(false);
            let mut values = Vec::new();
            let mut gradient = Vec::new();
            for (state, s) in solved.states.iter().zip(&solved.sensitivities) {
                let xs: Vec<ForwardValue> = (0..nx)
                    .map(|i| ForwardValue {
                        value: state[i],
                        derivatives: if sens {
                            (0..np).map(|j| s[j][i]).collect()
                        } else {
                            vec![0.0; np]
                        },
                    })
                    .collect();
                let ps: Vec<ForwardValue> = p
                    .iter()
                    .enumerate()
                    .map(|(j, v)| {
                        let mut d = vec![0.0; np];
                        if sens {
                            d[j] = 1.0;
                        }
                        ForwardValue {
                            value: *v,
                            derivatives: d,
                        }
                    })
                    .collect();
                let z = elimination.z_carrier(&xs, &ps, np)?;
                values.push(xs.iter().chain(&z).map(|v| v.value).collect::<Vec<f64>>());
                gradient.push(xs.iter().chain(&z).map(|v| v.derivatives.clone()).collect());
            }
            let initial_z = elimination
                .root(&problem.x0(), &problem.parameters())
                .map(|(z, _)| z)?;
            Ok(RouteOutput {
                values,
                gradient: sens.then_some(gradient),
                hessian: None,
                initial_z,
                steps: solved.steps,
                statistics: solved.statistics,
            })
        });
    let wall = started.elapsed().as_secs_f64();
    (result, elimination.counters.report(), wall)
}

// ---------------------------------------------------------------------------------------------
// Route (b): the whole system under a singular mass
// ---------------------------------------------------------------------------------------------

/// `[f; g]` on any carrier.
fn full<P: Problem, T: DualNumber>(problem: &P, y: &[T], p: &[T], d: usize) -> Vec<T> {
    let nx = problem.nx();
    let (x, z) = y.split_at(nx);
    let mut out = problem.f(x, z, p, d);
    out.extend(problem.g(x, z, p, d));
    out
}

/// `z_start`: `None` starts from the problem's inconsistent guess, which diffsol's consistent
/// initialization must repair; `Some` starts from a given (consistent) algebraic state.
fn route_b_first<P: Problem>(
    problem: &P,
    method: Method,
    rtol: f64,
    sens: bool,
    z_start: Option<Vec<f64>>,
) -> (Result<RouteOutput, String>, Value, f64) {
    let counters = Rc::new(Counters::default());
    let (nx, nz) = (problem.nx(), problem.nz());
    let n = nx + nz;
    let started = Instant::now();
    let rhs = {
        let (c, q) = (counters.clone(), problem.clone());
        move |y: &V, p: &V, _t: f64, out: &mut V| {
            Counters::bump(&c.rhs);
            let f = full(&q, &constants(&read(y), 0), &constants(&read(p), 0), 0);
            (0..n).for_each(|i| out[i] = f[i].value);
        }
    };
    let jac = {
        let (c, q) = (counters.clone(), problem.clone());
        move |y: &V, p: &V, _t: f64, v: &V, out: &mut V| {
            Counters::bump(&c.jac);
            let f = full(
                &q,
                &directional(&read(y), &read(v)),
                &constants(&read(p), 1),
                1,
            );
            (0..n).for_each(|i| out[i] = f[i].derivatives[0]);
        }
    };
    let sensitivity = {
        let (c, q) = (counters.clone(), problem.clone());
        move |y: &V, p: &V, _t: f64, v: &V, out: &mut V| {
            Counters::bump(&c.sens);
            let f = full(
                &q,
                &constants(&read(y), 1),
                &directional(&read(p), &read(v)),
                1,
            );
            (0..n).for_each(|i| out[i] = f[i].derivatives[0]);
        }
    };
    let mass = {
        let c = counters.clone();
        move |v: &V, _p: &V, _t: f64, beta: f64, y: &mut V| {
            Counters::bump(&c.mass);
            for i in 0..n {
                y[i] = if i < nx { v[i] } else { 0.0 } + beta * y[i];
            }
        }
    };
    let start: Vec<f64> = problem
        .x0()
        .into_iter()
        .chain(z_start.unwrap_or_else(|| problem.z_guess()))
        .collect();
    let init = move |_p: &V, _t: f64, y: &mut V| (0..n).for_each(|i| y[i] = start[i]);
    let init_sens = |_p: &V, _t: f64, _v: &V, y: &mut V| (0..y.len()).for_each(|i| y[i] = 0.0);
    let atol: Vec<f64> = problem.scale().iter().map(|s| rtol * s).collect();
    let built = OdeBuilder::<M>::new()
        .p(problem.parameters())
        .rtol(rtol)
        .atol(atol.clone())
        .sens_rtol(rtol)
        .sens_atol(
            atol.iter()
                .enumerate()
                .map(|(i, a)| {
                    if i >= nx && sensitivity_error_control() == SensControl::DifferentialOnly {
                        1e10
                    } else {
                        *a
                    }
                })
                .collect::<Vec<_>>(),
        );
    let built = if sensitivity_error_control() == SensControl::Excluded {
        built.turn_off_sensitivities_error_control()
    } else {
        built
    }
    .rhs_sens_implicit(rhs, jac, sensitivity)
    .init_sens(init, init_sens, n)
    .mass(mass)
    .build();
    let np = problem.parameters().len();
    let result = built
        .map_err(|e| format!("build: {e}"))
        .and_then(|ode| run_method!(ode, method, sens, &problem.times()))
        .map(|solved| RouteOutput {
            gradient: sens.then(|| {
                solved
                    .sensitivities
                    .iter()
                    .map(|s| (0..n).map(|i| (0..np).map(|j| s[j][i]).collect()).collect())
                    .collect()
            }),
            values: solved.states,
            hessian: None,
            initial_z: solved.initial_state[nx..].to_vec(),
            steps: solved.steps,
            statistics: solved.statistics,
        });
    let wall = started.elapsed().as_secs_f64();
    (result, counters.report(), wall)
}

// ---------------------------------------------------------------------------------------------
// Second order: the augmented jet system, `SecondOrderDual` through the right-hand side
// ---------------------------------------------------------------------------------------------

fn chunk_len(np: usize) -> usize {
    1 + np + np * (np + 1) / 2
}

fn unpack(chunk: &[f64], np: usize) -> SecondOrderDual {
    let mut hessian = FlatSquare::zeros(np);
    let mut k = 1 + np;
    for i in 0..np {
        for j in i..np {
            hessian[i][j] = chunk[k];
            hessian[j][i] = chunk[k];
            k += 1;
        }
    }
    SecondOrderDual {
        value: chunk[0],
        gradient: chunk[1..1 + np].to_vec(),
        hessian,
    }
}

fn pack(value: &SecondOrderDual, np: usize, out: &mut Vec<f64>) {
    out.push(value.value);
    out.extend_from_slice(&value.gradient);
    for i in 0..np {
        for j in i..np {
            out.push(value.hessian[i][j]);
        }
    }
}

fn parameter_jets(p: &[f64]) -> Vec<SecondOrderDual> {
    let np = p.len();
    p.iter()
        .enumerate()
        .map(|(j, v)| {
            let mut gradient = vec![0.0; np];
            gradient[j] = 1.0;
            SecondOrderDual {
                value: *v,
                gradient,
                hessian: FlatSquare::zeros(np),
            }
        })
        .collect()
}

/// The Newton matrix of an augmented jet solve.
#[derive(Clone, Copy, PartialEq, Debug)]
enum NewtonMatrix {
    /// Each slot's own `F_y`, the approximation `solve_ode_segment_second_order` starts from: it
    /// changes the Newton rate, never the root.
    BlockDiagonal,
    /// The whole augmented Jacobian by central differences of the augmented right-hand side
    /// (exact up to rounding where the right-hand side is quadratic, as Robertson's is).
    CentralDifference,
}

impl NewtonMatrix {
    fn name(self) -> &'static str {
        match self {
            NewtonMatrix::BlockDiagonal => "block_diagonal",
            NewtonMatrix::CentralDifference => "central_difference",
        }
    }
}

/// Second order on BDF: route (a) on the reduced jets, or route (b) on `[x; z]` jets under the
/// mass repeated on every slot.
fn second_order<P: Problem>(
    problem: &P,
    route_b: bool,
    rtol: f64,
    newton_matrix: NewtonMatrix,
    z_start: Option<Vec<f64>>,
) -> (Result<RouteOutput, String>, Value, f64) {
    let elimination = Rc::new(Elimination::new(problem.clone()));
    let (nx, nz) = (problem.nx(), problem.nz());
    let p0 = problem.parameters();
    let np = p0.len();
    let chunk = chunk_len(np);
    let n = if route_b { nx + nz } else { nx };
    let len = n * chunk;
    let started = Instant::now();
    // The augmented right-hand side on packed jets.
    let augmented = {
        let (e, q, p0) = (elimination.clone(), problem.clone(), p0.clone());
        Rc::new(move |y: &[f64]| -> Result<Vec<f64>, String> {
            let jets: Vec<SecondOrderDual> = (0..n)
                .map(|i| unpack(&y[i * chunk..(i + 1) * chunk], np))
                .collect();
            let ps = parameter_jets(&p0);
            let f = if route_b {
                full(&q, &jets, &ps, np)
            } else {
                e.rhs(&jets, &ps, np)?.0
            };
            let mut packed = Vec::with_capacity(len);
            f.iter().for_each(|v| pack(v, np, &mut packed));
            Ok(packed)
        })
    };
    let rhs = {
        let (e, a) = (elimination.clone(), augmented.clone());
        move |y: &V, _p: &V, _t: f64, out: &mut V| {
            Counters::bump(&e.counters.rhs);
            match a(&read(y)) {
                Ok(f) => (0..len).for_each(|i| out[i] = f[i]),
                Err(message) => {
                    e.counters.fail(message);
                    (0..len).for_each(|i| out[i] = f64::NAN);
                }
            }
        }
    };
    let floor: Vec<f64> = (0..len)
        .map(|i| 1e-3 * problem.scale()[i / chunk])
        .collect();
    let jac = {
        let (e, q, p0, a) = (
            elimination.clone(),
            problem.clone(),
            p0.clone(),
            augmented.clone(),
        );
        move |y: &V, _p: &V, _t: f64, v: &V, out: &mut V| {
            Counters::bump(&e.counters.jac);
            let y = read(y);
            let v = read(v);
            if newton_matrix == NewtonMatrix::CentralDifference {
                // `(F(y + h v) - F(y - h v)) / 2h`, `h` sized to the entries `v` moves.
                let weight: f64 = (0..len)
                    .map(|i| v[i].abs() * y[i].abs().max(floor[i]))
                    .sum();
                let norm: f64 = v.iter().map(|w| w.abs()).sum();
                if norm == 0.0 {
                    (0..len).for_each(|i| out[i] = 0.0);
                    return;
                }
                let h = 1e-7 * weight / (norm * norm);
                let shifted =
                    |sign: f64| -> Vec<f64> { (0..len).map(|i| y[i] + sign * h * v[i]).collect() };
                match (a(&shifted(1.0)), a(&shifted(-1.0))) {
                    (Ok(up), Ok(down)) => {
                        (0..len).for_each(|i| out[i] = (up[i] - down[i]) / (2.0 * h))
                    }
                    (Err(message), _) | (_, Err(message)) => {
                        e.counters.fail(message);
                        (0..len).for_each(|i| out[i] = f64::NAN);
                    }
                }
                return;
            }
            let values: Vec<f64> = (0..n).map(|i| y[i * chunk]).collect();
            let seeded: Vec<ForwardValue> = values
                .iter()
                .enumerate()
                .map(|(i, value)| {
                    let mut d = vec![0.0; n];
                    d[i] = 1.0;
                    ForwardValue {
                        value: *value,
                        derivatives: d,
                    }
                })
                .collect();
            let ps = constants(&p0, n);
            let f = if route_b {
                Ok(full(&q, &seeded, &ps, n))
            } else {
                e.rhs(&seeded, &ps, n).map(|(f, _)| f)
            };
            match f {
                Ok(f) => {
                    for i in 0..n {
                        for slot in 0..chunk {
                            out[i * chunk + slot] = (0..n)
                                .map(|k| f[i].derivatives[k] * v[k * chunk + slot])
                                .sum();
                        }
                    }
                }
                Err(message) => {
                    e.counters.fail(message);
                    (0..len).for_each(|i| out[i] = f64::NAN);
                }
            }
        }
    };
    let start: Vec<f64> = problem
        .x0()
        .into_iter()
        .chain(if route_b {
            z_start.unwrap_or_else(|| problem.z_guess())
        } else {
            vec![]
        })
        .flat_map(|v| {
            let mut c = vec![0.0; chunk];
            c[0] = v;
            c
        })
        .collect();
    let init = move |_p: &V, _t: f64, y: &mut V| (0..len).for_each(|i| y[i] = start[i]);
    let scale = problem.scale();
    let atol: Vec<f64> = (0..len).map(|i| rtol * scale[i / chunk]).collect();
    let builder = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(atol)
        .rhs_implicit(rhs, jac)
        .init(init, len);
    let times = problem.times();
    let solved = if route_b {
        let c = elimination.clone();
        builder
            .mass(move |v: &V, _p: &V, _t: f64, beta: f64, y: &mut V| {
                Counters::bump(&c.counters.mass);
                for i in 0..len {
                    y[i] = if i < nx * chunk { v[i] } else { 0.0 } + beta * y[i];
                }
            })
            .build()
            .map_err(|e| format!("build: {e}"))
            .and_then(|ode| run_method!(values ode, &times))
    } else {
        builder
            .build()
            .map_err(|e| format!("build: {e}"))
            .and_then(|ode| run_method!(values ode, &times))
    };
    let result = solved.and_then(|solved| {
        elimination.along_path.set(false);
        let mut values = Vec::new();
        let mut gradient = Vec::new();
        let mut hessian = Vec::new();
        for state in &solved.states {
            let mut jets: Vec<SecondOrderDual> = (0..n)
                .map(|i| unpack(&state[i * chunk..(i + 1) * chunk], np))
                .collect();
            if !route_b {
                let z = elimination.z_carrier(&jets, &parameter_jets(&p0), np)?;
                jets.extend(z);
            }
            values.push(jets.iter().map(|j| j.value).collect());
            gradient.push(jets.iter().map(|j| j.gradient.clone()).collect());
            hessian.push(jets.iter().map(|j| j.hessian.to_rows()).collect());
        }
        let initial_z = if route_b {
            (0..nz)
                .map(|i| solved.initial_state[(nx + i) * chunk])
                .collect()
        } else {
            elimination.root(&problem.x0(), &p0).map(|(z, _)| z)?
        };
        Ok(RouteOutput {
            values,
            gradient: Some(gradient),
            hessian: Some(hessian),
            initial_z,
            steps: solved.steps,
            statistics: solved.statistics,
        })
    });
    let wall = started.elapsed().as_secs_f64();
    (result, elimination.counters.report(), wall)
}

// ---------------------------------------------------------------------------------------------
// Comparisons
// ---------------------------------------------------------------------------------------------

/// The largest `|a - b| / (|b| + floor_s)` over times and states (`floor` per state).
fn value_error(got: &[Vec<f64>], reference: &[Vec<f64>], floor: &[f64]) -> (f64, f64) {
    let mut relative: f64 = 0.0;
    let mut absolute: f64 = 0.0;
    for (g, r) in got.iter().zip(reference) {
        for (s, (a, b)) in g.iter().zip(r).enumerate() {
            let d = (a - b).abs();
            absolute = absolute.max(d);
            relative = relative.max(d / (b.abs() + floor[s]));
        }
    }
    (relative, absolute)
}

/// The largest error of a derivative entry relative to the largest entry of the same state's
/// derivative over every time and parameter (so a derivative that passes through zero is judged
/// on its own scale).
fn flat_by_state(v: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let ns = v[0].len();
    (0..ns)
        .map(|s| v.iter().flat_map(|t| t[s].iter().copied()).collect())
        .collect()
}

fn derivative_error(got: &[Vec<Vec<f64>>], reference: &[Vec<Vec<f64>>]) -> f64 {
    let (g, r) = (flat_by_state(got), flat_by_state(reference));
    g.iter()
        .zip(&r)
        .map(|(gs, rs)| {
            let peak = rs.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-300);
            gs.iter()
                .zip(rs)
                .map(|(a, b)| (a - b).abs() / peak)
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

fn hessian_as_rows(h: &[Vec<Vec<Vec<f64>>>]) -> Vec<Vec<Vec<f64>>> {
    h.iter()
        .map(|t| {
            t.iter()
                .map(|s| s.iter().flatten().copied().collect())
                .collect()
        })
        .collect()
}

/// The solver's own error measure: an error relative to `|y| + scale`, where `atol = rtol scale`.
fn floors<P: Problem>(problem: &P) -> Vec<f64> {
    problem.scale()
}

fn record<P: Problem>(
    problem: &P,
    route: &str,
    method: &str,
    rtol: f64,
    order: usize,
    outcome: (Result<RouteOutput, String>, Value, f64),
    reference: &Reference,
) -> Value {
    let (result, counters, wall) = outcome;
    let mut entry = json!({
        "problem": problem.name(),
        "route": route,
        "method": method,
        "rtol": rtol,
        "order": order,
        "wall_seconds": wall,
        "counters": counters,
    });
    match result {
        Err(message) => {
            entry["outcome"] = json!("failed");
            entry["failure"] = json!(message);
        }
        Ok(out) => {
            let (relative, absolute) =
                value_error(&out.values, &reference.values, &floors(problem));
            let nx = problem.nx();
            let x_err = value_error(
                &out.values
                    .iter()
                    .map(|v| v[..nx].to_vec())
                    .collect::<Vec<_>>(),
                &reference
                    .values
                    .iter()
                    .map(|v| v[..nx].to_vec())
                    .collect::<Vec<_>>(),
                &floors(problem)[..nx],
            )
            .0;
            let z_err = value_error(
                &out.values
                    .iter()
                    .map(|v| v[nx..].to_vec())
                    .collect::<Vec<_>>(),
                &reference
                    .values
                    .iter()
                    .map(|v| v[nx..].to_vec())
                    .collect::<Vec<_>>(),
                &floors(problem)[nx..],
            )
            .0;
            entry["outcome"] = json!("solved");
            entry["value_relative_error"] = json!(relative);
            entry["value_absolute_error"] = json!(absolute);
            entry["x_relative_error"] = json!(x_err);
            entry["z_relative_error"] = json!(z_err);
            entry["steps"] = json!(out.steps);
            entry["solver_statistics"] = out.statistics.clone();
            if let Some(steps) = out.statistics["steps"].as_u64() {
                if let Some(it) = out.statistics["nonlinear_iterations"].as_u64() {
                    entry["solver_newton_iterations_per_step"] =
                        json!(it as f64 / steps.max(1) as f64);
                }
                if let Some(rhs) = entry["counters"]["rhs_calls"].as_u64() {
                    entry["rhs_calls_per_step"] = json!(rhs as f64 / steps.max(1) as f64);
                }
            }
            if let Some(solves) = entry["counters"]["newton_solves"].as_u64() {
                if solves > 0 {
                    let it = entry["counters"]["newton_iterations"].as_u64().unwrap_or(0);
                    entry["elimination_newton_iterations_per_solve"] =
                        json!(it as f64 / solves as f64);
                }
            }
            entry["initial_z"] = json!(out.initial_z);
            let z0_ref = &reference.values_at_zero;
            entry["initial_z_error"] = json!(out
                .initial_z
                .iter()
                .zip(z0_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max));
            if let Some(g) = &out.gradient {
                entry["gradient_error"] = json!(derivative_error(g, &reference.gradient));
                entry["reference_gradient_resolution"] = json!(reference.gradient_resolution);
            }
            if let Some(h) = &out.hessian {
                entry["hessian_error"] = json!(derivative_error(
                    &hessian_as_rows(h),
                    &hessian_as_rows(&reference.hessian)
                ));
                entry["reference_hessian_resolution"] = json!(reference.hessian_resolution);
            }
        }
    }
    entry
}

// ---------------------------------------------------------------------------------------------
// Studies
// ---------------------------------------------------------------------------------------------

fn best_of<F: FnMut() -> (Result<RouteOutput, String>, Value, f64)>(
    repeats: usize,
    mut run: F,
) -> (Result<RouteOutput, String>, Value, f64) {
    let mut best = run();
    for _ in 1..repeats {
        let next = run();
        if next.2 < best.2 {
            best.2 = next.2;
        }
    }
    best
}

fn sweep<P: Problem>(problem: &P, reference: &Reference, repeats: usize) -> Vec<Value> {
    let mut out = Vec::new();
    for &rtol in &TOLERANCES {
        for method in [Method::Bdf, Method::Esdirk34, Method::Tsit45] {
            let repeats = if method == Method::Tsit45 && problem.name() == "robertson" {
                1
            } else {
                repeats
            };
            // Values alone, then first order under each sensitivity error control.
            let controls = [
                (false, SensControl::Included),
                (true, SensControl::Included),
                (true, SensControl::Excluded),
                (true, SensControl::DifferentialOnly),
            ];
            for (sens, control) in controls {
                let order = usize::from(sens);
                if control != SensControl::DifferentialOnly {
                    let a = under(control, || {
                        best_of(repeats, || route_a_first(problem, method, rtol, sens))
                    });
                    let mut entry = record(
                        problem,
                        "a_nested_elimination",
                        method.name(),
                        rtol,
                        order,
                        a,
                        reference,
                    );
                    if sens {
                        entry["sensitivity_error_control"] = json!(control.name());
                    }
                    out.push(entry);
                }
                if method == Method::Tsit45 {
                    // Refused at setup (no mass); recorded once per tolerance.
                    if sens || control != SensControl::Included {
                        continue;
                    }
                }
                for consistent in [false, true] {
                    let z = consistent.then(|| reference.values_at_zero.clone());
                    let b = under(control, || {
                        best_of(repeats, || {
                            route_b_first(problem, method, rtol, sens, z.clone())
                        })
                    });
                    let mut entry = record(
                        problem,
                        "b_mass_matrix",
                        method.name(),
                        rtol,
                        order,
                        b,
                        reference,
                    );
                    entry["start"] = json!(start_name(consistent));
                    if sens {
                        entry["sensitivity_error_control"] = json!(control.name());
                    }
                    out.push(entry);
                }
            }
        }
        for newton in [NewtonMatrix::BlockDiagonal, NewtonMatrix::CentralDifference] {
            for (route_b, consistent) in [(false, false), (true, false), (true, true)] {
                let z = consistent.then(|| reference.values_at_zero.clone());
                let run = best_of(repeats, || {
                    second_order(problem, route_b, rtol, newton, z.clone())
                });
                let mut entry = record(
                    problem,
                    if route_b {
                        "b_mass_matrix"
                    } else {
                        "a_nested_elimination"
                    },
                    "bdf",
                    rtol,
                    2,
                    run,
                    reference,
                );
                entry["newton_matrix"] = json!(newton.name());
                if route_b {
                    entry["start"] = json!(start_name(consistent));
                }
                out.push(entry);
            }
        }
        eprintln!("{}: rtol {rtol:e} done", problem.name());
    }
    out
}

fn start_name(consistent: bool) -> &'static str {
    if consistent {
        "consistent"
    } else {
        "inconsistent_guess"
    }
}

fn summary(entry: &Value) -> String {
    format!(
        "{:>24} {:>22}{:>3} {:>9}{:>3}{:>3} {:>6.0e} o{} {:>8} val {:>9} grad {:>9} hess {:>9} steps {:>6} rhs {:>8} {:.3}s {}",
        entry["problem"].as_str().unwrap_or(""),
        entry["route"].as_str().unwrap_or(""),
        if entry["start"] == "consistent" { "+c" } else { "" },
        entry["method"].as_str().unwrap_or(""),
        if entry["newton_matrix"] == "central_difference" { "+fd" } else { "" },
        match entry["sensitivity_error_control"].as_str() {
            Some("excluded") => "-x",
            Some("differential_only") => "-d",
            _ => "",
        },
        entry["rtol"].as_f64().unwrap_or(0.0),
        entry["order"],
        entry["outcome"].as_str().unwrap_or(""),
        short(&entry["value_relative_error"]),
        short(&entry["gradient_error"]),
        short(&entry["hessian_error"]),
        entry["steps"],
        entry["counters"]["rhs_calls"],
        entry["wall_seconds"].as_f64().unwrap_or(0.0),
        entry["failure"].as_str().unwrap_or(""),
    )
}

fn short(v: &Value) -> String {
    v.as_f64().map_or("-".into(), |x| format!("{x:.1e}"))
}

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    // An argument runs one study alone (`linear`, `robertson`, `tmdd`, `near`, `fold`) and
    // writes no report.
    let only = std::env::args().nth(1);
    let wanted = |name: &str| only.as_deref().is_none_or(|o| o == name);
    let mut problems = Vec::new();
    let mut runs = Vec::new();

    // The linear closed form.
    let linear = Linear {
        p: [0.5, 1.0, -0.8, 2.0, 1.0],
    };
    if wanted("linear") {
        let mut reference = linear_reference(&linear);
        reference.attach_start(&linear, &oracle::LinearDae);
        problems.push(describe(&linear, &reference));
        runs.extend(sweep(&linear, &reference, 3));
    }

    // Robertson to 4e5.
    if wanted("robertson") {
        let started = Instant::now();
        let mut reference =
            oracle_reference(&Robertson, &RobertsonOracle, 12.0, 64, 1e-4, 1e-3, false);
        reference.attach_start(&Robertson, &RobertsonOracle);
        eprintln!("robertson oracle: {:.1}s", started.elapsed().as_secs_f64());
        problems.push(describe(&Robertson, &reference));
        runs.extend(sweep(&Robertson, &reference, 1));
    }

    // Quasi-equilibrium TMDD.
    if wanted("tmdd") {
        let started = Instant::now();
        let mut reference = oracle_reference(&Tmdd, &TmddOracle, 0.0, 16, 1e-4, 1e-3, true);
        reference.attach_start(&Tmdd, &TmddOracle);
        eprintln!("tmdd oracle: {:.1}s", started.elapsed().as_secs_f64());
        problems.push(describe(&Tmdd, &reference));
        runs.extend(sweep(&Tmdd, &reference, 3));
    }

    for entry in &runs {
        println!("{}", summary(entry));
    }

    let near_singular = if wanted("near") {
        near_singular_study()
    } else {
        Value::Null
    };
    let fold = if wanted("fold") {
        fold_study()
    } else {
        Value::Null
    };
    if only.is_some() {
        return;
    }

    let report = json!({
        "schema": "mantra.differential-class-spike/v1alpha1",
        "issue": 22,
        "spike": "E1 index-1 semi-explicit DAE",
        "diffsol": "0.16.2",
        "chord_steps": CHORD_STEPS,
        "tolerances": TOLERANCES,
        "atol_rule": "atol = rtol * scale, per state (problems[].scale)",
        "step_budget": STEP_BUDGET,
        "error_definitions": {
            "value_relative_error": "max over output times and states of |y - y_ref| / (|y_ref| + scale), the solver's own error measure (atol = rtol scale)",
            "gradient_error": "max over times, states, parameters of |d - d_ref| / max over that state's reference entries",
            "hessian_error": "as gradient_error over Hessian entries",
            "reference_gradient_resolution": "largest change between the reference's central differences at h and 2h, on the same scale (0 for a closed form)",
            "wall_seconds": "build plus solve plus the elimination of z at the outputs; minimum of the repeats",
        },
        "problems": problems,
        "runs": runs,
        "near_singular_g_z": near_singular,
        "fold": fold,
        "sbml_algebraic_rules": "validation/differential_classes/reports/dae_sbml_algebraic.json",
    });
    let path = format!("{root}validation/differential_classes/reports/dae.json");
    std::fs::create_dir_all(format!("{root}validation/differential_classes/reports")).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    eprintln!("wrote {path}");
}

fn describe<P: Problem>(problem: &P, reference: &Reference) -> Value {
    json!({
        "name": problem.name(),
        "nx": problem.nx(),
        "nz": problem.nz(),
        "parameters": problem.parameter_names().iter().zip(problem.parameters()).map(|(n, v)| json!({"name": n, "value": v})).collect::<Vec<_>>(),
        "x0": problem.x0(),
        "inconsistent_z_start": problem.z_guess(),
        "consistent_z0": reference.values_at_zero,
        "times": problem.times(),
        "scale": problem.scale(),
        "reference": {
            "source": reference.source,
            "oracle_estimated_relative_error": reference.oracle_error,
            "oracle_steps_per_interval": reference.oracle_steps,
            "gradient_resolution": reference.gradient_resolution,
            "hessian_resolution": reference.hessian_resolution,
            "values": reference.values,
        },
    })
}

impl Reference {
    fn attach_start<P: Problem, D: oracle::SemiExplicitDae>(&mut self, problem: &P, dae: &D) {
        self.values_at_zero = oracle::consistent_start(
            dae,
            &problem.parameters(),
            0.0,
            &problem.x0(),
            &problem.z_guess(),
        )
        .expect("consistent start");
    }
}

/// The linear DAE with `g_z = e` swept toward zero: the reduced system's eigenvalue is
/// `a - b c / e`, so the problem grows stiff as `1/e` and, at `e = 0`, is index 2 with an
/// inconsistent start.
fn near_singular_study() -> Value {
    let mut out = Vec::new();
    for e in [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-12, 0.0] {
        let problem = Linear {
            p: [0.5, 1.0, -0.8, 2.0, e],
        };
        let reference = (e > 0.0).then(|| {
            let mut r = linear_reference(&problem);
            r.values_at_zero = vec![(-0.8 * 1.0 + 2.0) / e];
            r
        });
        let cases = [
            (false, false, SensControl::Included),
            (false, false, SensControl::Excluded),
            (true, false, SensControl::Included),
            (true, true, SensControl::Included),
            (true, true, SensControl::DifferentialOnly),
            (true, true, SensControl::Excluded),
        ];
        for (route_b, consistent, control) in cases {
            let z = consistent
                .then(|| reference.as_ref().map(|r| r.values_at_zero.clone()))
                .flatten();
            if consistent && z.is_none() {
                continue;
            }
            let (result, counters, wall) = under(control, || {
                if route_b {
                    route_b_first(&problem, Method::Bdf, 1e-8, true, z)
                } else {
                    route_a_first(&problem, Method::Bdf, 1e-8, true)
                }
            });
            let mut entry = json!({
                "e": e,
                "route": if route_b { "b_mass_matrix" } else { "a_nested_elimination" },
                "start": if route_b { json!(start_name(consistent)) } else { Value::Null },
                "sensitivity_error_control": control.name(),
                "method": "bdf",
                "rtol": 1e-8,
                "wall_seconds": wall,
                "counters": counters,
            });
            match (result, &reference) {
                (Err(message), _) => {
                    entry["outcome"] = json!("failed");
                    entry["failure"] = json!(message);
                }
                (Ok(run), Some(r)) => {
                    entry["outcome"] = json!("solved");
                    entry["value_relative_error"] =
                        json!(value_error(&run.values, &r.values, &floors(&problem)).0);
                    entry["gradient_error"] = json!(derivative_error(
                        run.gradient.as_ref().unwrap(),
                        &r.gradient
                    ));
                    entry["steps"] = json!(run.steps);
                    entry["solver_statistics"] = run.statistics;
                    entry["initial_z"] = json!(run.initial_z);
                }
                (Ok(run), None) => {
                    entry["outcome"] = json!("solved_without_a_solution");
                    entry["values"] = json!(run.values);
                    entry["initial_z"] = json!(run.initial_z);
                    entry["steps"] = json!(run.steps);
                }
            }
            println!(
                "near-singular e={e:e} {:>22} {:>18} {:>17} {:>8} val {} grad {} steps {} {}",
                entry["route"].as_str().unwrap(),
                entry["start"].as_str().unwrap_or(""),
                control.name(),
                entry["outcome"].as_str().unwrap(),
                short(&entry["value_relative_error"]),
                short(&entry["gradient_error"]),
                entry["steps"],
                entry["failure"].as_str().unwrap_or("")
            );
            out.push(entry);
        }
    }
    json!({
        "problem": "x' = -a x + b z, 0 = e z - c x - d, (a, b, c, d) = (0.5, 1, -0.8, 2), x0 = 1",
        "runs": out,
    })
}

/// The fold: both routes on BDF (and route (a) on TSIT45) up to `2 - x = 1e-6` and past the fold.
fn fold_study() -> Value {
    let problem = Fold;
    let times = problem.times();
    let mut out = Vec::new();
    let runs: Vec<(&str, Method, bool, bool, SensControl)> = vec![
        (
            "a_nested_elimination",
            Method::Bdf,
            false,
            false,
            SensControl::Included,
        ),
        (
            "a_nested_elimination",
            Method::Tsit45,
            false,
            false,
            SensControl::Included,
        ),
        (
            "b_mass_matrix",
            Method::Bdf,
            true,
            false,
            SensControl::Included,
        ),
        (
            "b_mass_matrix",
            Method::Bdf,
            true,
            true,
            SensControl::Included,
        ),
        (
            "b_mass_matrix",
            Method::Bdf,
            true,
            true,
            SensControl::DifferentialOnly,
        ),
        (
            "b_mass_matrix",
            Method::Bdf,
            true,
            true,
            SensControl::Excluded,
        ),
        (
            "b_mass_matrix",
            Method::Esdirk34,
            true,
            true,
            SensControl::DifferentialOnly,
        ),
    ];
    for (route, method, b, consistent, control) in runs {
        let z0 = consistent.then(|| vec![fold_upper_branch(FOLD_X0).unwrap()]);
        // One output time at a time, so a failure past the fold leaves the earlier ones.
        let mut points = Vec::new();
        for (k, &t) in times.iter().enumerate() {
            let truncated = FoldUntil { end: t };
            let (result, counters, wall) = under(control, || {
                if b {
                    route_b_first(&truncated, method, 1e-8, true, z0.clone())
                } else {
                    route_a_first(&truncated, method, 1e-8, true)
                }
            });
            let x = FOLD_X0 + t;
            let exact = fold_upper_branch(x);
            let mut point = json!({
                "t": t,
                "x": x,
                "two_minus_x": 2.0 - x,
                "exact_upper_branch_z": exact,
                "exact_dz_dr": exact.map(|z| -t / (3.0 * z * z - 3.0)),
                "wall_seconds": wall,
                "counters": counters,
                "index": k,
            });
            match result {
                Err(message) => {
                    point["outcome"] = json!("failed");
                    point["failure"] = json!(message);
                }
                Ok(run) => {
                    let z = run.values.last().unwrap()[1];
                    let dz = run.gradient.as_ref().unwrap().last().unwrap()[1][0];
                    point["outcome"] = json!("solved");
                    point["z"] = json!(z);
                    point["dz_dr"] = json!(dz);
                    point["steps"] = json!(run.steps);
                    if let Some(e) = exact {
                        point["z_error"] = json!((z - e).abs());
                        let exact_dz = -t / (3.0 * e * e - 3.0);
                        point["dz_dr_relative_error"] =
                            json!((dz - exact_dz).abs() / exact_dz.abs());
                    } else {
                        point["note"] = json!(
                            "no root on the upper branch: a solved point is on another branch"
                        );
                    }
                }
            }
            println!(
                "fold {route:>22} {:>18} {:>17} {:>9} t={t} {:>8} z {} dz {} {}",
                if b { start_name(consistent) } else { "" },
                control.name(),
                method.name(),
                point["outcome"].as_str().unwrap(),
                short(&point["z"]),
                short(&point["dz_dr"]),
                point["failure"].as_str().unwrap_or("")
            );
            points.push(point);
        }
        out.push(json!({
            "route": route,
            "start": if b { json!(start_name(consistent)) } else { Value::Null },
            "sensitivity_error_control": control.name(),
            "method": method.name(),
            "rtol": 1e-8,
            "points": points,
        }));
    }
    json!({
        "problem": "x' = r, 0 = z^3 - 3 z + x, x0 = -1.9, r = 1, upper branch z = 2 cos(acos(-x/2)/3); g_z = 3 z^2 - 3 vanishes at x = 2 (t = 3.9)",
        "runs": out,
    })
}

/// [`Fold`] solved to one time only.
#[derive(Clone)]
struct FoldUntil {
    end: f64,
}

impl Problem for FoldUntil {
    fn name(&self) -> &'static str {
        "fold"
    }
    fn nx(&self) -> usize {
        1
    }
    fn nz(&self) -> usize {
        1
    }
    fn parameters(&self) -> Vec<f64> {
        Fold.parameters()
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        Fold.parameter_names()
    }
    fn x0(&self) -> Vec<f64> {
        Fold.x0()
    }
    fn z_guess(&self) -> Vec<f64> {
        Fold.z_guess()
    }
    fn times(&self) -> Vec<f64> {
        vec![self.end]
    }
    fn scale(&self) -> Vec<f64> {
        Fold.scale()
    }
    fn f<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], d: usize) -> Vec<T> {
        Fold.f(x, z, p, d)
    }
    fn g<T: DualNumber>(&self, x: &[T], z: &[T], p: &[T], d: usize) -> Vec<T> {
        Fold.g(x, z, p, d)
    }
}
