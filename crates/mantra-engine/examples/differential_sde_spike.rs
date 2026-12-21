//! Research spike E4 of issue #22: Ito stochastic differential equations
//! `dX = f(X, p) dt + G(p) dW`, observed as `y = H X + e`. Nothing here is production code.
//!
//! It measures, and writes to `validation/differential_classes/reports/sde.json`:
//!
//! 1. **Simulation** by Euler-Maruyama on keyed Wiener streams. Each driver's path is a virtual
//!    Brownian tree: a fixed base grid of cells, each cell one `KeyedRng` stream keyed
//!    `(seed, replicate, subject, driver, cell)` whose first draw is the cell's increment and whose
//!    next draws are the Brownian-bridge midpoints in breadth-first order; below a declared prefix
//!    depth a node has its own keyed stream, and a time between the deepest nodes its own. The value
//!    of `W` at any time is therefore a function of that time alone, never of which other times
//!    were asked for, so an observation-only record (an off-grid branch step that never feeds back
//!    into the path) leaves every other point bit-for-bit unchanged. Strong and weak orders on an
//!    Ornstein-Uhlenbeck process (exact transition law) and on geometric Brownian motion (exact
//!    pathwise solution), the zero-diffusion identity, the distance to MANTRA's adaptive ODE, and
//!    thread invariance over replicates.
//! 2. **An exact likelihood**: the continuous-discrete Kalman innovation likelihood of a linear
//!    SDE, generic over `mantra_model::DualNumber`, with `exp(A dt)` and the affine offset from the
//!    engine's Pade exponential (`matrix_exponential::expm_generic`) and the process covariance by
//!    Van Loan's block exponential; exact gradients (`ForwardValue`) and Hessians
//!    (`SecondOrderDual`) checked against central differences and against the independent
//!    joint-Gaussian oracle `mantra_reference::sde`.
//! 3. **Information and identifiability**: the oracle's exact Fisher information of the records,
//!    the production Hessian's Monte Carlo mean against it, and the spectrum and the
//!    process-versus-measurement noise confounding as the sampling gap grows.
//!
//! Run with `cargo run --release -p mantra-engine --example differential_sde_spike`.

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::matrix_exponential::expm_generic;
use mantra_engine::prior_whitening::inverse_from_cholesky;
use mantra_engine::{simulate_subject, KeyedRng};
use mantra_exec::{map_outer, Axis};
use mantra_model::eigen::symmetric_eigen;
use mantra_model::{
    canonical_tuples, cholesky, load_model_package, DualNumber, ForwardValue,
    GenericOdeBackendChoice, GenericOdeSolverPolicy, Grading, HigherOrderDual, SecondOrderDual,
};
use mantra_reference::jet::Jet3;
use mantra_reference::sde::{evaluate, joint_gaussian, LinearSdeJets};
use mantra_types::math;
use serde_json::{json, Value};

const SEED: u64 = 20_261_221;
/// Bridge levels whose midpoints come from the cell's own stream, in breadth-first order.
const PREFIX_DEPTH: u32 = 12;
/// Deepest tree level; below it a time gets one bridge draw of its own.
const TREE_DEPTH: u32 = 40;

// ------------------------------------------------------------------------------------------------
// Keyed Wiener streams: a virtual Brownian tree per driver.
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct StreamKey<'a> {
    seed: u64,
    replicate: usize,
    subject: &'a str,
}

struct Cell {
    stream: KeyedRng,
    draws: Vec<f64>,
}

impl Cell {
    /// The cell stream's `j`-th standard normal (0: the increment; `2^(l-1) + i`: the midpoint of
    /// interval `i` of level `l - 1`).
    fn normal(&mut self, j: usize) -> f64 {
        while self.draws.len() <= j {
            self.draws.push(self.stream.sample_standard_normal());
        }
        self.draws[j]
    }
}

struct Driver<'a> {
    key: StreamKey<'a>,
    name: &'a str,
    h: f64,
    cells: Vec<Cell>,
    /// `W(k h)`.
    base: Vec<f64>,
}

fn bridge_mid(wa: f64, wb: f64, width: f64, z: f64) -> f64 {
    0.5 * (wa + wb) + (0.25 * width).sqrt() * z
}

impl<'a> Driver<'a> {
    fn new(key: StreamKey<'a>, name: &'a str, h: f64) -> Self {
        Self {
            key,
            name,
            h,
            cells: Vec::new(),
            base: vec![0.0],
        }
    }

    fn purpose(&self, cell: usize) -> String {
        format!("sde-wiener/v0/driver={}/cell={cell}", self.name)
    }

    fn ensure(&mut self, cell: usize) {
        while self.cells.len() <= cell {
            let k = self.cells.len();
            let purpose = self.purpose(k);
            let mut entry = Cell {
                stream: KeyedRng::new(
                    self.key.seed,
                    None,
                    self.key.replicate,
                    self.key.subject,
                    &purpose,
                ),
                draws: Vec::new(),
            };
            let z = entry.normal(0);
            let next = self.base[k] + self.h.sqrt() * z;
            self.cells.push(entry);
            self.base.push(next);
        }
    }

    /// `W` at the `2^level + 1` points `k h + h g / 2^level` of cell `k`.
    fn cell_grid(&mut self, cell: usize, level: u32) -> Vec<f64> {
        assert!(level <= PREFIX_DEPTH);
        self.ensure(cell);
        let n = 1usize << level;
        let mut w = vec![0.0; n + 1];
        w[0] = self.base[cell];
        w[n] = self.base[cell + 1];
        let h = self.h;
        let entry = &mut self.cells[cell];
        for l in 1..=level {
            let parents = 1usize << (l - 1);
            let span = n >> (l - 1);
            let width = h / parents as f64;
            for i in 0..parents {
                let a = i * span;
                let b = a + span;
                let z = entry.normal(parents + i);
                w[a + span / 2] = bridge_mid(w[a], w[b], width, z);
            }
        }
        w
    }

    /// `W(tau)` for any `tau >= 0`, a function of `tau` alone.
    fn at(&mut self, tau: f64) -> f64 {
        let h = self.h;
        let k = (tau / h).floor() as usize;
        self.ensure(k);
        let t_k = k as f64 * h;
        if tau == t_k {
            return self.base[k];
        }
        let purpose = self.purpose(k);
        let (mut a_t, mut b_t) = (t_k, (k + 1) as f64 * h);
        let (mut wa, mut wb) = (self.base[k], self.base[k + 1]);
        let mut index: u64 = 0;
        for l in 1..=TREE_DEPTH {
            let parents = 1u64 << (l - 1);
            let width = h / parents as f64;
            let mid_t = t_k + h * ((2 * index + 1) as f64 / (1u64 << l) as f64);
            let z = if l <= PREFIX_DEPTH {
                self.cells[k].normal((parents + index) as usize)
            } else {
                KeyedRng::new(
                    self.key.seed,
                    None,
                    self.key.replicate,
                    self.key.subject,
                    &format!("{purpose}/node={l}:{index}"),
                )
                .sample_standard_normal()
            };
            let wm = bridge_mid(wa, wb, width, z);
            if tau == mid_t {
                return wm;
            }
            if tau < mid_t {
                b_t = mid_t;
                wb = wm;
                index *= 2;
            } else {
                a_t = mid_t;
                wa = wm;
                index = 2 * index + 1;
            }
        }
        let z = KeyedRng::new(
            self.key.seed,
            None,
            self.key.replicate,
            self.key.subject,
            &format!("{purpose}/time={:016x}", tau.to_bits()),
        )
        .sample_standard_normal();
        let span = b_t - a_t;
        wa + (tau - a_t) / span * (wb - wa) + ((tau - a_t) * (b_t - tau) / span).sqrt() * z
    }
}

// ------------------------------------------------------------------------------------------------
// Euler-Maruyama on the tree.
// ------------------------------------------------------------------------------------------------

type DriftFn<'a> = &'a (dyn Fn(&[f64], &mut [f64]) + Sync);
type DiffusionFn<'a> = &'a (dyn Fn(&[f64], &mut [f64]) + Sync);

struct SdeSpec<'a> {
    n: usize,
    drivers: Vec<&'a str>,
    drift: DriftFn<'a>,
    /// Row-major `n x d` diffusion `G(x)`.
    diffusion: DiffusionFn<'a>,
    x0: Vec<f64>,
}

struct PathOut {
    grid_states: Vec<Vec<f64>>,
    observation_states: Vec<Vec<f64>>,
}

fn grid_time(s: usize, per: usize, h: f64) -> f64 {
    (s / per) as f64 * h + h * ((s % per) as f64 / per as f64)
}

/// Euler-Maruyama over `cells` base cells refined to `level`, with each observation an off-grid
/// branch step from the last solver point at or before it.
fn simulate_em(
    spec: &SdeSpec,
    drivers: &mut [Driver],
    base_h: f64,
    level: u32,
    cells: usize,
    observations: &[f64],
) -> PathOut {
    let per = 1usize << level;
    let d = spec.drivers.len();
    let n = spec.n;
    let w: Vec<Vec<f64>> = drivers
        .iter_mut()
        .map(|driver| {
            let mut out = Vec::with_capacity(cells * per + 1);
            for k in 0..cells {
                let g = driver.cell_grid(k, level);
                if k == 0 {
                    out.push(g[0]);
                }
                out.extend_from_slice(&g[1..]);
            }
            out
        })
        .collect();
    let hs = base_h / per as f64;
    let mut states = Vec::with_capacity(cells * per + 1);
    states.push(spec.x0.clone());
    let mut f = vec![0.0; n];
    let mut g = vec![0.0; n * d];
    for s in 0..cells * per {
        let x = &states[s];
        (spec.drift)(x, &mut f);
        (spec.diffusion)(x, &mut g);
        let next: Vec<f64> = (0..n)
            .map(|i| {
                let mut noise = 0.0;
                for j in 0..d {
                    noise += g[i * d + j] * (w[j][s + 1] - w[j][s]);
                }
                x[i] + hs * f[i] + noise
            })
            .collect();
        states.push(next);
    }
    let mut observation_states = Vec::with_capacity(observations.len());
    for &tau in observations {
        let mut s = ((tau / hs).floor() as usize).min(cells * per);
        while s < cells * per && grid_time(s + 1, per, base_h) <= tau {
            s += 1;
        }
        while grid_time(s, per, base_h) > tau {
            s -= 1;
        }
        let t_s = grid_time(s, per, base_h);
        if t_s == tau {
            observation_states.push(states[s].clone());
            continue;
        }
        let x = &states[s];
        (spec.drift)(x, &mut f);
        (spec.diffusion)(x, &mut g);
        let w_tau: Vec<f64> = drivers.iter_mut().map(|driver| driver.at(tau)).collect();
        observation_states.push(
            (0..n)
                .map(|i| {
                    let mut noise = 0.0;
                    for j in 0..d {
                        noise += g[i * d + j] * (w_tau[j] - w[j][s]);
                    }
                    x[i] + (tau - t_s) * f[i] + noise
                })
                .collect(),
        );
    }
    PathOut {
        grid_states: states,
        observation_states,
    }
}

/// Deterministic Euler on the same grid, with the same partial step to an off-grid time.
fn euler(spec: &SdeSpec, base_h: f64, level: u32, cells: usize, observations: &[f64]) -> PathOut {
    let per = 1usize << level;
    let n = spec.n;
    let hs = base_h / per as f64;
    let mut states = vec![spec.x0.clone()];
    let mut f = vec![0.0; n];
    for s in 0..cells * per {
        let x = &states[s];
        (spec.drift)(x, &mut f);
        let next: Vec<f64> = (0..n).map(|i| x[i] + hs * f[i]).collect();
        states.push(next);
    }
    let observation_states = observations
        .iter()
        .map(|&tau| {
            let mut s = ((tau / hs).floor() as usize).min(cells * per);
            while s < cells * per && grid_time(s + 1, per, base_h) <= tau {
                s += 1;
            }
            while grid_time(s, per, base_h) > tau {
                s -= 1;
            }
            let t_s = grid_time(s, per, base_h);
            if t_s == tau {
                return states[s].clone();
            }
            let x = &states[s];
            (spec.drift)(x, &mut f);
            (0..n).map(|i| x[i] + (tau - t_s) * f[i]).collect()
        })
        .collect();
    PathOut {
        grid_states: states,
        observation_states,
    }
}

/// The comparator a naive implementation gives: one stream per driver consumed in time order,
/// with every observation time a step boundary.
fn simulate_naive(
    spec: &SdeSpec,
    key: StreamKey,
    step: f64,
    steps: usize,
    observations: &[f64],
) -> PathOut {
    let n = spec.n;
    let d = spec.drivers.len();
    let mut streams: Vec<KeyedRng> = spec
        .drivers
        .iter()
        .map(|name| {
            KeyedRng::new(
                key.seed,
                None,
                key.replicate,
                key.subject,
                &format!("sde-naive/driver={name}"),
            )
        })
        .collect();
    let mut times: Vec<(f64, Option<usize>, Option<usize>)> = (0..=steps)
        .map(|s| (s as f64 * step, Some(s), None))
        .collect();
    for (o, &tau) in observations.iter().enumerate() {
        times.push((tau, None, Some(o)));
    }
    times.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut x = spec.x0.clone();
    let mut t = 0.0;
    let mut grid_states = vec![Vec::new(); steps + 1];
    let mut observation_states = vec![Vec::new(); observations.len()];
    let mut f = vec![0.0; n];
    let mut g = vec![0.0; n * d];
    for (tau, grid, obs) in times {
        let dt = tau - t;
        if dt > 0.0 {
            (spec.drift)(&x, &mut f);
            (spec.diffusion)(&x, &mut g);
            let dw: Vec<f64> = streams
                .iter_mut()
                .map(|s| dt.sqrt() * s.sample_standard_normal())
                .collect();
            x = (0..n)
                .map(|i| {
                    let mut noise = 0.0;
                    for j in 0..d {
                        noise += g[i * d + j] * dw[j];
                    }
                    x[i] + dt * f[i] + noise
                })
                .collect();
            t = tau;
        }
        if let Some(s) = grid {
            grid_states[s] = x.clone();
        }
        if let Some(o) = obs {
            observation_states[o] = x.clone();
        }
    }
    PathOut {
        grid_states,
        observation_states,
    }
}

fn bits_equal(a: &[Vec<f64>], b: &[Vec<f64>]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| {
            x.len() != y.len()
                || x.iter()
                    .zip(y.iter())
                    .any(|(u, v)| u.to_bits() != v.to_bits())
        })
        .count()
}

fn slope(h: &[f64], err: &[f64]) -> f64 {
    let x: Vec<f64> = h.iter().map(|v| math::ln(*v)).collect();
    let y: Vec<f64> = err.iter().map(|v| math::ln(*v)).collect();
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let sxy: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
    sxy / sxx
}

fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

// ------------------------------------------------------------------------------------------------
// Section 1: simulation.
// ------------------------------------------------------------------------------------------------

/// The fixture `two_compartment_iv_bolus` drift at its typical values, `[Central, Peripheral]`.
const TWO_CPT_A: [[f64; 2]; 2] = [[-0.6, 0.2], [0.4, -0.2]];

fn two_cpt_drift(x: &[f64], out: &mut [f64]) {
    out[0] = TWO_CPT_A[0][0] * x[0] + TWO_CPT_A[0][1] * x[1];
    out[1] = TWO_CPT_A[1][0] * x[0] + TWO_CPT_A[1][1] * x[1];
}

const OU_THETA: f64 = 2.0;
const OU_MU: f64 = 0.5;
const OU_SIGMA: f64 = 0.6;
const OU_X0: f64 = 1.5;
const GBM_LAMBDA: f64 = 2.0;
const GBM_MU: f64 = 1.0;
const ORDER_BASE_H: f64 = 0.25;
const ORDER_CELLS: usize = 4;
const ORDER_LEVELS: u32 = 8;
const ORDER_REFERENCE_LEVEL: u32 = 12;

fn ou_drift(x: &[f64], out: &mut [f64]) {
    out[0] = OU_THETA * (OU_MU - x[0]);
}
fn ou_diffusion(_x: &[f64], out: &mut [f64]) {
    out[0] = OU_SIGMA;
}
fn gbm_drift(x: &[f64], out: &mut [f64]) {
    out[0] = GBM_LAMBDA * x[0];
}
fn gbm_diffusion(x: &[f64], out: &mut [f64]) {
    out[0] = GBM_MU * x[0];
}

/// One replicate's final states at every level and the reference, both processes.
#[derive(Clone, Debug, PartialEq)]
struct OrderReplicate {
    ou: Vec<f64>,
    ou_reference: f64,
    gbm: Vec<f64>,
    gbm_exact: f64,
}

fn order_replicate(replicate: usize, max_level: u32, reference: bool) -> OrderReplicate {
    let key = StreamKey {
        seed: SEED,
        replicate,
        subject: "orders",
    };
    let ou = SdeSpec {
        n: 1,
        drivers: vec!["w"],
        drift: &ou_drift,
        diffusion: &ou_diffusion,
        x0: vec![OU_X0],
    };
    let gbm = SdeSpec {
        n: 1,
        drivers: vec!["w"],
        drift: &gbm_drift,
        diffusion: &gbm_diffusion,
        x0: vec![1.0],
    };
    // One tree serves both processes and every level: the same Brownian path.
    let mut drivers = vec![Driver::new(key, "w", ORDER_BASE_H)];
    let mut ou_final = Vec::new();
    let mut gbm_final = Vec::new();
    for level in 0..=max_level {
        ou_final.push(
            simulate_em(&ou, &mut drivers, ORDER_BASE_H, level, ORDER_CELLS, &[])
                .grid_states
                .last()
                .unwrap()[0],
        );
        gbm_final.push(
            simulate_em(&gbm, &mut drivers, ORDER_BASE_H, level, ORDER_CELLS, &[])
                .grid_states
                .last()
                .unwrap()[0],
        );
    }
    let ou_reference = if reference {
        simulate_em(
            &ou,
            &mut drivers,
            ORDER_BASE_H,
            ORDER_REFERENCE_LEVEL,
            ORDER_CELLS,
            &[],
        )
        .grid_states
        .last()
        .unwrap()[0]
    } else {
        f64::NAN
    };
    drivers[0].ensure(ORDER_CELLS - 1);
    let w_t = drivers[0].base[ORDER_CELLS];
    let t = ORDER_BASE_H * ORDER_CELLS as f64;
    let gbm_exact = math::exp((GBM_LAMBDA - 0.5 * GBM_MU * GBM_MU) * t + GBM_MU * w_t);
    OrderReplicate {
        ou: ou_final,
        ou_reference,
        gbm: gbm_final,
        gbm_exact,
    }
}

fn section_orders() -> Value {
    let strong_replicates = 2000;
    let weak_replicates = 20_000;
    let weak_levels = 5;
    let t_end = ORDER_BASE_H * ORDER_CELLS as f64;

    // Thread invariance: the strong study at 1, 2 and 8 threads.
    let mut runs = Vec::new();
    let mut timings = Vec::new();
    for threads in [1usize, 2, 8] {
        let start = Instant::now();
        let run = map_outer(Axis::Replicate, Some(threads), strong_replicates, |r| {
            order_replicate(r, ORDER_LEVELS, true)
        })
        .expect("strong study");
        timings.push(json!({"threads": threads, "seconds": start.elapsed().as_secs_f64()}));
        runs.push(run);
    }
    let bitwise = |a: &[OrderReplicate], b: &[OrderReplicate]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| {
                let mut values_x = x.ou.clone();
                values_x.extend(&x.gbm);
                values_x.push(x.ou_reference);
                values_x.push(x.gbm_exact);
                let mut values_y = y.ou.clone();
                values_y.extend(&y.gbm);
                values_y.push(y.ou_reference);
                values_y.push(y.gbm_exact);
                values_x
                    .iter()
                    .zip(&values_y)
                    .any(|(u, v)| u.to_bits() != v.to_bits())
            })
            .count()
    };
    let mismatches_2 = bitwise(&runs[0], &runs[1]);
    let mismatches_8 = bitwise(&runs[0], &runs[2]);
    println!("thread invariance: replicates differing 1 vs 2 threads = {mismatches_2}, 1 vs 8 = {mismatches_8}");
    let run = &runs[0];

    let mut strong_rows = Vec::new();
    let (mut hs, mut ou_err, mut gbm_err) = (Vec::new(), Vec::new(), Vec::new());
    for level in 0..=ORDER_LEVELS as usize {
        let h = ORDER_BASE_H / (1u64 << level) as f64;
        let ou_abs: Vec<f64> = run
            .iter()
            .map(|r| (r.ou[level] - r.ou_reference).abs())
            .collect();
        let gbm_abs: Vec<f64> = run
            .iter()
            .map(|r| (r.gbm[level] - r.gbm_exact).abs())
            .collect();
        let (ou_mean, ou_sd) = mean_sd(&ou_abs);
        let (gbm_mean, gbm_sd) = mean_sd(&gbm_abs);
        let se = |sd: f64| sd / (strong_replicates as f64).sqrt();
        strong_rows.push(json!({
            "level": level, "h": h,
            "ou_strong_error": ou_mean, "ou_strong_error_se": se(ou_sd),
            "gbm_strong_error": gbm_mean, "gbm_strong_error_se": se(gbm_sd),
        }));
        hs.push(h);
        ou_err.push(ou_mean);
        gbm_err.push(gbm_mean);
    }
    let ou_strong_slope = slope(&hs[2..], &ou_err[2..]);
    let gbm_strong_slope = slope(&hs[2..], &gbm_err[2..]);
    println!("strong order: OU slope {ou_strong_slope:.3}, GBM slope {gbm_strong_slope:.3}");

    // Weak order. Exact moments of the OU law and of Euler-Maruyama's own law (a recursion).
    let exact_mean = OU_MU + (OU_X0 - OU_MU) * math::exp(-OU_THETA * t_end);
    let exact_var =
        OU_SIGMA * OU_SIGMA / (2.0 * OU_THETA) * (1.0 - math::exp(-2.0 * OU_THETA * t_end));
    let exact_second = exact_var + exact_mean * exact_mean;
    let em_law = |h: f64| {
        let steps = (t_end / h).round() as usize;
        let (mut mean, mut var) = (OU_X0, 0.0);
        for _ in 0..steps {
            mean += h * OU_THETA * (OU_MU - mean);
            var = (1.0 - OU_THETA * h) * (1.0 - OU_THETA * h) * var + OU_SIGMA * OU_SIGMA * h;
        }
        (mean, var)
    };
    let start = Instant::now();
    let weak_run = map_outer(Axis::Replicate, Some(8), weak_replicates, |r| {
        order_replicate(strong_replicates + r, weak_levels, false)
    })
    .expect("weak study");
    let weak_seconds = start.elapsed().as_secs_f64();
    let mut weak_rows = Vec::new();
    let (mut whs, mut weak_mean_err, mut weak_second_err, mut gbm_weak_err) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for level in 0..=ORDER_LEVELS as usize {
        let h = ORDER_BASE_H / (1u64 << level) as f64;
        let (law_mean, law_var) = em_law(h);
        let law_second = law_var + law_mean * law_mean;
        let gbm_em_mean = math::powf(1.0 + GBM_LAMBDA * h, t_end / h);
        let gbm_exact_mean = math::exp(GBM_LAMBDA * t_end);
        let mut row = json!({
            "level": level, "h": h,
            "ou_em_law_mean": law_mean, "ou_em_law_second_moment": law_second,
            "ou_weak_error_mean": (law_mean - exact_mean).abs(),
            "ou_weak_error_second_moment": (law_second - exact_second).abs(),
            "gbm_weak_error_mean": (gbm_em_mean - gbm_exact_mean).abs(),
        });
        if level <= weak_levels as usize {
            let squares: Vec<f64> = weak_run.iter().map(|r| r.ou[level] * r.ou[level]).collect();
            let finals: Vec<f64> = weak_run.iter().map(|r| r.ou[level]).collect();
            let (mc_second, sd_second) = mean_sd(&squares);
            let (mc_mean, sd_mean) = mean_sd(&finals);
            let se_second = sd_second / (weak_replicates as f64).sqrt();
            let se_mean = sd_mean / (weak_replicates as f64).sqrt();
            row["mc_second_moment"] = json!(mc_second);
            row["mc_second_moment_se"] = json!(se_second);
            row["mc_minus_em_law_second_moment_z"] = json!((mc_second - law_second) / se_second);
            row["mc_minus_exact_second_moment_z"] = json!((mc_second - exact_second) / se_second);
            row["mc_mean"] = json!(mc_mean);
            row["mc_minus_em_law_mean_z"] = json!((mc_mean - law_mean) / se_mean);
        }
        weak_rows.push(row);
        whs.push(h);
        weak_mean_err.push((law_mean - exact_mean).abs());
        weak_second_err.push((law_second - exact_second).abs());
        gbm_weak_err.push((gbm_em_mean - gbm_exact_mean).abs());
    }
    let weak_mean_slope = slope(&whs[2..], &weak_mean_err[2..]);
    let weak_second_slope = slope(&whs[2..], &weak_second_err[2..]);
    let gbm_weak_slope = slope(&whs[2..], &gbm_weak_err[2..]);
    println!(
        "weak order: OU mean {weak_mean_slope:.3}, OU second moment {weak_second_slope:.3}, GBM mean {gbm_weak_slope:.3}"
    );

    json!({
        "ou": {"theta": OU_THETA, "mu": OU_MU, "sigma": OU_SIGMA, "x0": OU_X0, "t_end": t_end},
        "gbm": {"lambda": GBM_LAMBDA, "mu": GBM_MU, "x0": 1.0, "t_end": t_end},
        "base_grid": {"h": ORDER_BASE_H, "cells": ORDER_CELLS},
        "strong": {
            "replicates": strong_replicates,
            "ou_reference": format!("Euler-Maruyama on the same tree at level {ORDER_REFERENCE_LEVEL} (h = {})", ORDER_BASE_H / (1u64 << ORDER_REFERENCE_LEVEL) as f64),
            "gbm_reference": "exact pathwise solution X0 exp((lambda - mu^2/2) T + mu W(T)) on the same W(T)",
            "rows": strong_rows,
            "ou_slope_levels_2_to_8": ou_strong_slope,
            "gbm_slope_levels_2_to_8": gbm_strong_slope,
        },
        "weak": {
            "replicates": weak_replicates,
            "monte_carlo_levels": weak_levels,
            "seconds": weak_seconds,
            "exact_mean": exact_mean, "exact_second_moment": exact_second,
            "rows": weak_rows,
            "ou_mean_slope_levels_2_to_8": weak_mean_slope,
            "ou_second_moment_slope_levels_2_to_8": weak_second_slope,
            "gbm_mean_slope_levels_2_to_8": gbm_weak_slope,
        },
        "thread_invariance": {
            "replicates": strong_replicates,
            "replicates_differing_1_vs_2_threads": mismatches_2,
            "replicates_differing_1_vs_8_threads": mismatches_8,
            "timings": timings,
        },
    })
}

fn section_bridge() -> Value {
    let sigma = [2.0, 1.0];
    let drift = two_cpt_drift;
    let diffusion = move |_x: &[f64], out: &mut [f64]| {
        out[0] = sigma[0];
        out[1] = 0.0;
        out[2] = 0.0;
        out[3] = sigma[1];
    };
    let spec = SdeSpec {
        n: 2,
        drivers: vec!["central", "peripheral"],
        drift: &drift,
        diffusion: &diffusion,
        x0: vec![100.0, 0.0],
    };
    let base_h = 0.25;
    let level = 2;
    let cells = 64; // 16 h
    let observations = [0.3, 0.5, 1.0, 1.7, 2.0, 4.0, 5.55, 8.0, 16.0];
    let inserted = [3.1234, 1.70001, 0.5 + 1.0 / 64.0];
    let replicates = 200;
    let mut tree_grid_mismatch = 0usize;
    let mut tree_obs_mismatch = 0usize;
    let mut tree_grid_compared = 0usize;
    let mut tree_obs_compared = 0usize;
    let mut naive_grid_changed = 0usize;
    let mut naive_obs_changed = 0usize;
    let mut node_consistency_mismatch = 0usize;
    let mut node_consistency_compared = 0usize;
    for r in 0..replicates {
        let key = StreamKey {
            seed: SEED,
            replicate: r,
            subject: "bridge",
        };
        let make = || {
            spec.drivers
                .iter()
                .map(|name| Driver::new(key, name, base_h))
                .collect::<Vec<_>>()
        };
        let mut with = observations.to_vec();
        with.extend_from_slice(&inserted);
        // Fresh trees for each simulation: nothing is shared but the keys.
        let original = simulate_em(&spec, &mut make(), base_h, level, cells, &observations);
        let augmented = simulate_em(&spec, &mut make(), base_h, level, cells, &with);
        tree_grid_mismatch += bits_equal(&original.grid_states, &augmented.grid_states);
        tree_grid_compared += original.grid_states.len();
        tree_obs_mismatch += bits_equal(
            &original.observation_states,
            &augmented.observation_states[..observations.len()],
        );
        tree_obs_compared += observations.len();
        // The level grid and the point query give the same bits at every node.
        let mut drivers = make();
        for driver in drivers.iter_mut() {
            for k in 0..4 {
                let grid = driver.cell_grid(k, 6);
                let mut fresh = Driver::new(key, driver.name, base_h);
                for (g, value) in grid.iter().enumerate() {
                    let t = k as f64 * base_h + base_h * (g as f64 / 64.0);
                    node_consistency_compared += 1;
                    if fresh.at(t).to_bits() != value.to_bits() {
                        node_consistency_mismatch += 1;
                    }
                }
            }
        }
        let naive_original = simulate_naive(&spec, key, base_h / 4.0, cells * 4, &observations);
        let naive_augmented = simulate_naive(&spec, key, base_h / 4.0, cells * 4, &with);
        naive_grid_changed += bits_equal(&naive_original.grid_states, &naive_augmented.grid_states);
        naive_obs_changed += bits_equal(
            &naive_original.observation_states,
            &naive_augmented.observation_states[..observations.len()],
        );
    }
    println!(
        "bridge invariance: tree grid mismatches {tree_grid_mismatch}/{tree_grid_compared}, observation mismatches {tree_obs_mismatch}/{tree_obs_compared}; naive changed {naive_grid_changed} grid, {naive_obs_changed} observations"
    );

    // The tree's joint law at off-node times (Monte Carlo).
    let law_replicates = 20_000;
    let times = [0.3, 1.7, 1.70001, 3.1234, 5.55, 1.75];
    let draws = map_outer(Axis::Replicate, Some(8), law_replicates, |r| {
        let key = StreamKey {
            seed: SEED,
            replicate: r,
            subject: "bridge-law",
        };
        let mut driver = Driver::new(key, "w", base_h);
        times.iter().map(|&t| driver.at(t)).collect::<Vec<f64>>()
    })
    .expect("bridge law");
    let n = law_replicates as f64;
    let mut law_rows = Vec::new();
    for (i, &t) in times.iter().enumerate() {
        let values: Vec<f64> = draws.iter().map(|d| d[i]).collect();
        let second = values.iter().map(|v| v * v).sum::<f64>() / n;
        // Var(W^2) = 2 t^2 for W ~ N(0, t).
        let se = (2.0 * t * t / n).sqrt();
        law_rows
            .push(json!({"time": t, "mean_square": second, "expected": t, "z": (second - t) / se}));
    }
    let increments: Vec<f64> = draws.iter().map(|d| d[2] - d[1]).collect();
    let gap = times[2] - times[1];
    let inc_second = increments.iter().map(|v| v * v).sum::<f64>() / n;
    let inc_se = (2.0 * gap * gap / n).sqrt();

    json!({
        "model": "fixture two_compartment_iv_bolus drift at typical values, two named drivers (central sigma 2, peripheral sigma 1), x0 = [100, 0]",
        "base_grid_h": base_h, "solver_level": level, "solver_h": base_h / 4.0, "cells": cells,
        "prefix_depth": PREFIX_DEPTH, "tree_depth": TREE_DEPTH,
        "observations": observations, "inserted_observations": inserted,
        "replicates": replicates,
        "tree": {
            "grid_states_compared": tree_grid_compared,
            "grid_states_differing": tree_grid_mismatch,
            "observation_states_compared": tree_obs_compared,
            "observation_states_differing": tree_obs_mismatch,
            "grid_versus_point_query_nodes_compared": node_consistency_compared,
            "grid_versus_point_query_nodes_differing": node_consistency_mismatch,
        },
        "naive_sequential_stream": {
            "description": "one stream per driver consumed in time order, every observation a step boundary",
            "grid_states_compared": tree_grid_compared,
            "grid_states_differing": naive_grid_changed,
            "observation_states_compared": tree_obs_compared,
            "observation_states_differing": naive_obs_changed,
        },
        "tree_law_monte_carlo": {
            "replicates": law_replicates,
            "mean_square_by_time": law_rows,
            "increment_1_7_to_1_70001": {"gap": gap, "mean_square": inc_second, "z": (inc_second - gap) / inc_se},
        },
    })
}

fn section_zero_diffusion() -> Value {
    let drift = two_cpt_drift;
    let zero = |_x: &[f64], out: &mut [f64]| out.fill(0.0);
    let spec = SdeSpec {
        n: 2,
        drivers: vec!["central", "peripheral"],
        drift: &drift,
        diffusion: &zero,
        x0: vec![100.0, 0.0],
    };
    let model_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model")
        .package
        .compile()
        .expect("compile model");
    let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
    let document = load_event_document(events_bytes).expect("events").document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];
    let integrator = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let ode = simulate_subject(&plan, subject, &[0.0], integrator).expect("adaptive ODE");
    let auto = simulate_subject(&plan, subject, &[0.0], GenericOdeSolverPolicy::default())
        .expect("auto backend");
    let times: Vec<f64> = ode.iter().map(|p| p.time).collect();
    let a: Vec<Vec<f64>> = TWO_CPT_A.iter().map(|row| row.to_vec()).collect();
    let exact: Vec<f64> = times
        .iter()
        .map(|&t| {
            let phi = mantra_reference::ode::expm(&a, t);
            phi[0][0] * 100.0
        })
        .collect();
    let max_rel = |values: &[f64]| {
        values
            .iter()
            .zip(&exact)
            .map(|(v, e)| ((v - e) / e).abs())
            .fold(0.0_f64, f64::max)
    };
    let ode_values: Vec<f64> = ode.iter().map(|p| p.prediction).collect();
    let auto_values: Vec<f64> = auto.iter().map(|p| p.prediction).collect();
    let base_h = 0.25;
    let cells = 64;
    let mut rows = Vec::new();
    let (mut hs, mut errs) = (Vec::new(), Vec::new());
    let mut all_identical = true;
    for level in 0..=6u32 {
        let key = StreamKey {
            seed: SEED,
            replicate: 0,
            subject: "zero-diffusion",
        };
        let mut drivers: Vec<Driver> = spec
            .drivers
            .iter()
            .map(|name| Driver::new(key, name, base_h))
            .collect();
        let em = simulate_em(&spec, &mut drivers, base_h, level, cells, &times);
        let det = euler(&spec, base_h, level, cells, &times);
        let grid_diff = bits_equal(&em.grid_states, &det.grid_states);
        let obs_diff = bits_equal(&em.observation_states, &det.observation_states);
        all_identical &= grid_diff == 0 && obs_diff == 0;
        let central: Vec<f64> = em.observation_states.iter().map(|x| x[0]).collect();
        let h = base_h / (1u64 << level) as f64;
        let rel_exact = max_rel(&central);
        let rel_ode = central
            .iter()
            .zip(&ode_values)
            .map(|(v, e)| ((v - e) / e).abs())
            .fold(0.0_f64, f64::max);
        hs.push(h);
        errs.push(rel_exact);
        rows.push(json!({
            "level": level, "h": h,
            "grid_states_differing_from_euler": grid_diff,
            "observation_states_differing_from_euler": obs_diff,
            "max_relative_distance_to_exact": rel_exact,
            "max_relative_distance_to_adaptive_ode": rel_ode,
        }));
    }
    let euler_slope = slope(&hs, &errs);
    println!(
        "zero diffusion: identical to Euler = {all_identical}; Euler order {euler_slope:.3}; adaptive ODE vs exact {:.2e}",
        max_rel(&ode_values)
    );
    json!({
        "fixture": "fixtures/two_compartment_iv_bolus (Central amount, eta = 0)",
        "observation_times": times,
        "em_identical_to_euler_at_every_level": all_identical,
        "rows": rows,
        "euler_relative_error_slope": euler_slope,
        "adaptive_ode_integrator_max_relative_error_vs_exact": max_rel(&ode_values),
        "auto_backend_max_relative_error_vs_exact": max_rel(&auto_values),
        "exact": "mantra_reference::ode::expm (Taylor scaling and squaring) times the dose",
    })
}

// ------------------------------------------------------------------------------------------------
// Section 2: the continuous-discrete Kalman innovation likelihood, generic over DualNumber.
// ------------------------------------------------------------------------------------------------

struct KalmanModel<T> {
    a: Vec<Vec<T>>,
    b: Vec<T>,
    q: Vec<Vec<T>>,
    h: Vec<f64>,
    r: T,
    m0: Vec<T>,
    p0: Vec<Vec<T>>,
}

fn zeros<T: DualNumber>(rows: usize, cols: usize, d: usize) -> Vec<Vec<T>> {
    vec![vec![T::constant(0.0, d); cols]; rows]
}

fn mat_mul<T: DualNumber>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>> {
    let d = a[0][0].dimension();
    let mut out = zeros(a.len(), b[0].len(), d);
    for i in 0..a.len() {
        for j in 0..b[0].len() {
            let mut acc = T::constant(0.0, d);
            for k in 0..b.len() {
                acc = acc.add_owned(&a[i][k].multiply(&b[k][j]));
            }
            out[i][j] = acc;
        }
    }
    out
}

fn transpose<T: DualNumber>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    (0..a[0].len())
        .map(|j| (0..a.len()).map(|i| a[i][j].clone()).collect())
        .collect()
}

fn symmetrize<T: DualNumber>(a: &mut [Vec<T>]) {
    for i in 0..a.len() {
        for j in 0..i {
            let s = a[i][j].add(&a[j][i]).scale(0.5);
            a[i][j] = s.clone();
            a[j][i] = s;
        }
    }
}

/// `(exp(A dt), integral_0^dt exp(A s) b ds, Qd)`.
type Transition<T> = (Vec<Vec<T>>, Vec<T>, Vec<Vec<T>>);

/// `exp(A dt)`, `integral_0^dt exp(A s) b ds` and Van Loan's process covariance.
fn transition<T: DualNumber>(
    model: &KalmanModel<T>,
    dt: f64,
) -> mantra_types::Result<Transition<T>> {
    let n = model.a.len();
    let d = model.r.dimension();
    let mut augmented = zeros(n + 1, n + 1, d);
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = model.a[i][j].clone();
        }
        augmented[i][n] = model.b[i].clone();
    }
    let e = expm_generic(&augmented, dt)?;
    let phi: Vec<Vec<T>> = (0..n).map(|i| e[i][..n].to_vec()).collect();
    let offset: Vec<T> = (0..n).map(|i| e[i][n].clone()).collect();
    let (qd, _) = van_loan_doubling(&model.a, &model.q, dt)?;
    Ok((phi, offset, qd))
}

/// Van Loan (1978): `exp([[-A, Q], [0, A']] dt) = [[., F^-1 Qd], [0, F']]`, so `Qd = G22' G12`.
fn van_loan<T: DualNumber>(
    a: &[Vec<T>],
    q: &[Vec<T>],
    dt: f64,
) -> mantra_types::Result<Vec<Vec<T>>> {
    let n = a.len();
    let d = a[0][0].dimension();
    let mut block = zeros(2 * n, 2 * n, d);
    for i in 0..n {
        for j in 0..n {
            block[i][j] = a[i][j].scale(-1.0);
            block[i][n + j] = q[i][j].clone();
            block[n + i][n + j] = a[j][i].clone();
        }
    }
    let e = expm_generic(&block, dt)?;
    let g12: Vec<Vec<T>> = (0..n).map(|i| e[i][n..].to_vec()).collect();
    let g22: Vec<Vec<T>> = (0..n).map(|i| e[n + i][n..].to_vec()).collect();
    let mut qd = mat_mul(&transpose(&g22), &g12);
    symmetrize(&mut qd);
    Ok(qd)
}

/// Van Loan on a sub-step `tau = dt / 2^s` with `|A|_inf tau <= 1/2`, then `s` doublings
/// `Qd(2 tau) = Phi(tau) Qd(tau) Phi(tau)' + Qd(tau)`, `Phi(2 tau) = Phi(tau)^2`. The single block
/// exponential holds `exp(-A dt)`, which grows as `exp(|lambda_max| dt)`; the sub-step never does.
fn van_loan_doubling<T: DualNumber>(
    a: &[Vec<T>],
    q: &[Vec<T>],
    dt: f64,
) -> mantra_types::Result<(Vec<Vec<T>>, usize)> {
    let norm = a
        .iter()
        .map(|row| row.iter().map(|entry| entry.value().abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mut doublings = 0usize;
    while norm * dt / (1u64 << doublings) as f64 > 0.5 && doublings < 60 {
        doublings += 1;
    }
    let tau = dt / (1u64 << doublings) as f64;
    let mut qd = van_loan(a, q, tau)?;
    let mut phi = expm_generic(a, tau)?;
    for _ in 0..doublings {
        let spread = mat_mul(&mat_mul(&phi, &qd), &transpose(&phi));
        for i in 0..qd.len() {
            for j in 0..qd.len() {
                qd[i][j] = spread[i][j].add(&qd[i][j]);
            }
        }
        symmetrize(&mut qd);
        phi = mat_mul(&phi, &phi);
    }
    Ok((qd, doublings))
}

/// Negative log-likelihood of `y` at `times` (increasing, from 0) by the Kalman innovations.
fn kalman_nll<T: DualNumber>(
    model: &KalmanModel<T>,
    times: &[f64],
    y: &[f64],
) -> mantra_types::Result<T> {
    let n = model.a.len();
    let d = model.r.dimension();
    let mut m = model.m0.clone();
    let mut p = model.p0.clone();
    let mut t = 0.0;
    let mut nll = T::constant(0.0, d);
    let ln_two_pi = math::ln(2.0 * std::f64::consts::PI);
    for (&tau, &obs) in times.iter().zip(y) {
        let dt = tau - t;
        if dt > 0.0 {
            let (phi, offset, qd) = transition(model, dt)?;
            m = (0..n)
                .map(|i| {
                    let mut acc = offset[i].clone();
                    for j in 0..n {
                        acc = acc.add_owned(&phi[i][j].multiply(&m[j]));
                    }
                    acc
                })
                .collect();
            let fp = mat_mul(&phi, &p);
            p = mat_mul(&fp, &transpose(&phi));
            for i in 0..n {
                for j in 0..n {
                    p[i][j] = p[i][j].add(&qd[i][j]);
                }
            }
            symmetrize(&mut p);
            t = tau;
        }
        // Innovation v = y - h'm, S = h'Ph + r.
        let mut predicted = T::constant(0.0, d);
        for i in 0..n {
            if model.h[i] != 0.0 {
                predicted = predicted.add_owned(&m[i].scale(model.h[i]));
            }
        }
        let ph: Vec<T> = (0..n)
            .map(|i| {
                let mut acc = T::constant(0.0, d);
                for j in 0..n {
                    if model.h[j] != 0.0 {
                        acc = acc.add_owned(&p[i][j].scale(model.h[j]));
                    }
                }
                acc
            })
            .collect();
        let mut s = model.r.clone();
        for i in 0..n {
            if model.h[i] != 0.0 {
                s = s.add_owned(&ph[i].scale(model.h[i]));
            }
        }
        let v = T::constant(obs, d).subtract(&predicted);
        let term = s
            .log()?
            .add(&v.multiply(&v).divide(&s))
            .add(&T::constant(ln_two_pi, d))
            .scale(0.5);
        nll = nll.add_owned(&term);
        let k: Vec<T> = ph.iter().map(|x| x.divide(&s)).collect();
        for i in 0..n {
            m[i] = m[i].add(&k[i].multiply(&v));
        }
        for i in 0..n {
            for j in 0..n {
                p[i][j] = p[i][j].subtract(&k[i].multiply(&ph[j]));
            }
        }
        symmetrize(&mut p);
    }
    Ok(nll)
}

/// OU `dX = theta (mu - X) dt + sigma_w dW`, `y = X + e`, coordinates
/// `(ln theta, mu, ln sigma_w, ln sigma_e)`, `X(0) = x0` known.
fn ou_model<T: DualNumber>(p: &[T], x0: f64) -> KalmanModel<T> {
    let d = p[0].dimension();
    let theta = p[0].exp();
    let sw = p[2].exp();
    let se = p[3].exp();
    KalmanModel {
        a: vec![vec![theta.scale(-1.0)]],
        b: vec![theta.multiply(&p[1])],
        q: vec![vec![sw.multiply(&sw)]],
        h: vec![1.0],
        r: se.multiply(&se),
        m0: vec![T::constant(x0, d)],
        p0: vec![vec![T::constant(0.0, d)]],
    }
}

fn ou_jets(point: &[f64], x0: f64) -> LinearSdeJets {
    let m = point.len();
    let theta = Jet3::variable(m, 0, point[0]).exp();
    let mu = Jet3::variable(m, 1, point[1]);
    let sw = Jet3::variable(m, 2, point[2]).exp();
    let se = Jet3::variable(m, 3, point[3]).exp();
    LinearSdeJets {
        a: vec![vec![theta.neg()]],
        b: vec![theta.mul(&mu)],
        q: vec![vec![sw.mul(&sw)]],
        h: vec![1.0],
        measurement_variance: se.mul(&se),
        m0: vec![Jet3::constant(m, x0)],
        p0: vec![vec![Jet3::constant(m, 0.0)]],
    }
}

const PK_DOSE: f64 = 100.0;
const PK_V: f64 = 10.0;

/// Oral one-compartment with process noise on the central amount:
/// `d depot = -ka depot dt`, `d central = (ka depot - k central) dt + sigma_w dW`,
/// `y = central / V + e`, coordinates `(ln ka, ln k, ln sigma_w, ln sigma_e)`.
fn pk_model<T: DualNumber>(p: &[T]) -> KalmanModel<T> {
    let d = p[0].dimension();
    let ka = p[0].exp();
    let k = p[1].exp();
    let sw = p[2].exp();
    let se = p[3].exp();
    let zero = || T::constant(0.0, d);
    KalmanModel {
        a: vec![
            vec![ka.scale(-1.0), zero()],
            vec![ka.clone(), k.scale(-1.0)],
        ],
        b: vec![zero(), zero()],
        q: vec![vec![zero(), zero()], vec![zero(), sw.multiply(&sw)]],
        h: vec![0.0, 1.0 / PK_V],
        r: se.multiply(&se),
        m0: vec![T::constant(PK_DOSE, d), zero()],
        p0: vec![vec![zero(), zero()], vec![zero(), zero()]],
    }
}

fn pk_jets(point: &[f64]) -> LinearSdeJets {
    let m = point.len();
    let ka = Jet3::variable(m, 0, point[0]).exp();
    let k = Jet3::variable(m, 1, point[1]).exp();
    let sw = Jet3::variable(m, 2, point[2]).exp();
    let se = Jet3::variable(m, 3, point[3]).exp();
    let zero = || Jet3::constant(m, 0.0);
    LinearSdeJets {
        a: vec![vec![ka.neg(), zero()], vec![ka.clone(), k.neg()]],
        b: vec![zero(), zero()],
        q: vec![vec![zero(), zero()], vec![zero(), sw.mul(&sw)]],
        h: vec![0.0, 1.0 / PK_V],
        measurement_variance: se.mul(&se),
        m0: vec![Jet3::constant(m, PK_DOSE), zero()],
        p0: vec![vec![zero(), zero()], vec![zero(), zero()]],
    }
}

#[derive(Clone, Copy)]
enum Family {
    Ou(f64),
    Pk,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Ou(_) => "ornstein_uhlenbeck",
            Family::Pk => "oral_one_compartment_process_noise",
        }
    }
    fn coordinates(self) -> [&'static str; 4] {
        match self {
            Family::Ou(_) => ["ln_theta", "mu", "ln_sigma_w", "ln_sigma_e"],
            Family::Pk => ["ln_ka", "ln_k", "ln_sigma_w", "ln_sigma_e"],
        }
    }
    fn model<T: DualNumber>(self, p: &[T]) -> KalmanModel<T> {
        match self {
            Family::Ou(x0) => ou_model(p, x0),
            Family::Pk => pk_model(p),
        }
    }
    fn jets(self, point: &[f64]) -> LinearSdeJets {
        match self {
            Family::Ou(x0) => ou_jets(point, x0),
            Family::Pk => pk_jets(point),
        }
    }
}

fn plain(point: &[f64]) -> Vec<ForwardValue> {
    point
        .iter()
        .map(|&v| ForwardValue::constant(v, 0))
        .collect()
}

fn forward(point: &[f64]) -> Vec<ForwardValue> {
    let d = point.len();
    (0..d)
        .map(|i| {
            let mut v = ForwardValue::constant(point[i], d);
            v.derivatives[i] = 1.0;
            v
        })
        .collect()
}

fn second(point: &[f64]) -> Vec<SecondOrderDual> {
    let d = point.len();
    (0..d)
        .map(|i| {
            let mut v = SecondOrderDual::constant(point[i], d);
            v.gradient[i] = 1.0;
            v
        })
        .collect()
}

fn third(point: &[f64]) -> Vec<HigherOrderDual> {
    let d = point.len();
    (0..d)
        .map(|i| {
            let mut v = HigherOrderDual::constant(point[i], d);
            v.d1[i] = 1.0;
            v
        })
        .collect()
}

/// The third-order pass: value, gradient, Hessian and every third derivative, against the
/// first- and second-order carriers and central differences of the second-order Hessian.
fn third_order_check(family: Family, point: &[f64], times: &[f64], y: &[f64]) -> Value {
    let d = point.len();
    let start = Instant::now();
    let v = kalman_nll(&family.model(&third(point)), times, y).expect("kalman third order");
    let seconds = start.elapsed().as_secs_f64();
    let (value, gradient) = nll_gradient(family, point, times, y);
    let hessian = nll_hessian(family, point, times, y);
    let tuples = canonical_tuples(d, 3);
    let packed = v.d3.as_packed_slice();
    assert_eq!(packed.len(), tuples.len(), "dense third-order layout");
    let step = 1e-5;
    let mut fd_third = vec![vec![vec![0.0; d]; d]; d];
    for k in 0..d {
        let mut up = point.to_vec();
        let mut down = point.to_vec();
        up[k] += step;
        down[k] -= step;
        let hu = nll_hessian(family, &up, times, y);
        let hd = nll_hessian(family, &down, times, y);
        for i in 0..d {
            for j in 0..d {
                fd_third[i][j][k] = (hu[i][j] - hd[i][j]) / (2.0 * step);
            }
        }
    }
    let mut third_vs_fd = 0.0_f64;
    let grading = Grading::dense();
    for tuple in &tuples {
        let entry = packed[grading.packed_offset(tuple, d)];
        let fd = fd_third[tuple[0]][tuple[1]][tuple[2]];
        third_vs_fd = third_vs_fd.max((entry - fd).abs() / (1.0 + fd.abs()));
    }
    let gradient_vs_first = (0..d)
        .map(|i| (v.d1[i] - gradient[i]).abs() / (1.0 + gradient[i].abs()))
        .fold(0.0_f64, f64::max);
    let mut hessian_vs_second = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            hessian_vs_second = hessian_vs_second
                .max((v.d2.get(i, j) - hessian[i][j]).abs() / (1.0 + hessian[i][j].abs()));
        }
    }
    json!({
        "carrier": "HigherOrderDual (dense, through order 4 as the literal default)",
        "seconds": seconds,
        "value_relative_difference_vs_first_order_pass": rel(v.value, value),
        "gradient_max_scaled_difference_vs_first_order_pass": gradient_vs_first,
        "hessian_max_scaled_difference_vs_second_order_pass": hessian_vs_second,
        "third_derivatives": tuples.len(),
        "third_derivative_max_scaled_difference_vs_central_differences_of_hessian": third_vs_fd,
    })
}

fn nll_value(family: Family, point: &[f64], times: &[f64], y: &[f64]) -> f64 {
    kalman_nll(&family.model(&plain(point)), times, y)
        .expect("kalman value")
        .value
}

fn nll_gradient(family: Family, point: &[f64], times: &[f64], y: &[f64]) -> (f64, Vec<f64>) {
    let v = kalman_nll(&family.model(&forward(point)), times, y).expect("kalman gradient");
    (v.value, v.derivatives)
}

fn nll_hessian(family: Family, point: &[f64], times: &[f64], y: &[f64]) -> Vec<Vec<f64>> {
    let v = kalman_nll(&family.model(&second(point)), times, y).expect("kalman hessian");
    let d = point.len();
    (0..d).map(|i| v.hessian[i].to_vec()).collect()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// Draws one record set from the exact joint law (the oracle's mean and covariance values).
fn draw_records(mean: &[f64], lower: &[Vec<f64>], key: StreamKey) -> Vec<f64> {
    let mut rng = KeyedRng::new(key.seed, None, key.replicate, key.subject, "records");
    let z: Vec<f64> = (0..mean.len())
        .map(|_| rng.sample_standard_normal())
        .collect();
    (0..mean.len())
        .map(|i| mean[i] + (0..=i).map(|k| lower[i][k] * z[k]).sum::<f64>())
        .collect()
}

struct Design {
    label: String,
    family: Family,
    point: Vec<f64>,
    times: Vec<f64>,
}

fn likelihood_checks(design: &Design, fisher_replicates: usize) -> Value {
    let family = design.family;
    let law = joint_gaussian(&family.jets(&design.point), &design.times).expect("oracle law");
    let mean: Vec<f64> = law.mean.iter().map(|j| j.v).collect();
    let cov: Vec<Vec<f64>> = law
        .covariance
        .iter()
        .map(|row| row.iter().map(|e| e.v).collect())
        .collect();
    let lower = cholesky(&cov).expect("joint covariance factor");
    let y = draw_records(
        &mean,
        &lower,
        StreamKey {
            seed: SEED,
            replicate: 0,
            subject: &design.label,
        },
    );
    let oracle = evaluate(&law, &y).expect("oracle evaluation");
    let start = Instant::now();
    let (value, gradient) = nll_gradient(family, &design.point, &design.times, &y);
    let gradient_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let hessian = nll_hessian(family, &design.point, &design.times, &y);
    let hessian_seconds = start.elapsed().as_secs_f64();
    let d = design.point.len();
    let value_rel = rel(value, -oracle.log_likelihood);
    let grad_vs_oracle = (0..d)
        .map(|i| (gradient[i] + oracle.score[i]).abs() / (1.0 + oracle.score[i].abs()))
        .fold(0.0_f64, f64::max);
    let step = 1e-5;
    let mut fd_grad = vec![0.0; d];
    let mut fd_hess = vec![vec![0.0; d]; d];
    for i in 0..d {
        let mut up = design.point.clone();
        let mut down = design.point.clone();
        up[i] += step;
        down[i] -= step;
        fd_grad[i] = (nll_value(family, &up, &design.times, &y)
            - nll_value(family, &down, &design.times, &y))
            / (2.0 * step);
        let gu = nll_gradient(family, &up, &design.times, &y).1;
        let gd = nll_gradient(family, &down, &design.times, &y).1;
        for j in 0..d {
            fd_hess[i][j] = (gu[j] - gd[j]) / (2.0 * step);
        }
    }
    let grad_vs_fd = (0..d)
        .map(|i| (gradient[i] - fd_grad[i]).abs() / (1.0 + fd_grad[i].abs()))
        .fold(0.0_f64, f64::max);
    let mut hess_vs_oracle = 0.0_f64;
    let mut hess_vs_fd = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            let o = oracle.observed_information[i][j];
            hess_vs_oracle = hess_vs_oracle.max((hessian[i][j] - o).abs() / (1.0 + o.abs()));
            hess_vs_fd =
                hess_vs_fd.max((hessian[i][j] - fd_hess[i][j]).abs() / (1.0 + fd_hess[i][j].abs()));
        }
    }
    // Monte Carlo mean of the production observed information against the exact Fisher
    // information, on records drawn from the exact law.
    let mut fisher_check = Value::Null;
    if fisher_replicates > 0 {
        let hessians = map_outer(Axis::Replicate, Some(8), fisher_replicates, |r| {
            let records = draw_records(
                &mean,
                &lower,
                StreamKey {
                    seed: SEED,
                    replicate: r + 1,
                    subject: &design.label,
                },
            );
            nll_hessian(family, &design.point, &design.times, &records)
        })
        .expect("fisher replicates");
        let n = fisher_replicates as f64;
        let mut max_z = 0.0_f64;
        let mut max_rel_dev = 0.0_f64;
        let mut entries = Vec::new();
        for i in 0..d {
            for j in i..d {
                let values: Vec<f64> = hessians.iter().map(|h| h[i][j]).collect();
                let (m, sd) = mean_sd(&values);
                let exact = oracle.fisher_information[i][j];
                let se = sd / n.sqrt();
                let scale =
                    (oracle.fisher_information[i][i] * oracle.fisher_information[j][j]).sqrt();
                max_rel_dev = max_rel_dev.max((m - exact).abs() / scale);
                // An entry the records do not move (the mean-only coordinate's own curvature) has
                // a rounding-level spread: it is compared by its relative difference, not a z.
                if se <= 1e-12 * exact.abs().max(1.0) {
                    entries.push(json!({"i": i, "j": j, "exact": exact, "monte_carlo_mean": m, "se": se, "data_independent": true, "relative_difference": rel(m, exact)}));
                } else {
                    let z = (m - exact) / se;
                    max_z = max_z.max(z.abs());
                    entries.push(json!({"i": i, "j": j, "exact": exact, "monte_carlo_mean": m, "se": se, "z": z}));
                }
            }
        }
        fisher_check = json!({
            "replicates": fisher_replicates,
            "max_abs_z_over_data_dependent_entries": max_z,
            "max_deviation_over_sqrt_diagonal_product": max_rel_dev,
            "entries": entries,
        });
    }
    let third = third_order_check(family, &design.point, &design.times, &y);
    println!("{}: third order {third}", design.label);
    println!(
        "{}: value rel {value_rel:.2e}, grad vs oracle {grad_vs_oracle:.2e}, grad vs fd {grad_vs_fd:.2e}, hess vs oracle {hess_vs_oracle:.2e}, hess vs fd {hess_vs_fd:.2e}",
        design.label
    );
    json!({
        "label": design.label,
        "family": family.name(),
        "coordinates": family.coordinates(),
        "point": design.point,
        "times": design.times,
        "records": y,
        "kalman_negative_log_likelihood": value,
        "oracle_negative_log_likelihood": -oracle.log_likelihood,
        "value_relative_difference": value_rel,
        "kalman_gradient": gradient,
        "oracle_negative_score": oracle.score.iter().map(|s| -s).collect::<Vec<_>>(),
        "gradient_max_scaled_difference_vs_oracle": grad_vs_oracle,
        "gradient_max_scaled_difference_vs_central_differences": grad_vs_fd,
        "hessian_max_scaled_difference_vs_oracle_observed_information": hess_vs_oracle,
        "hessian_max_scaled_difference_vs_central_differences_of_gradient": hess_vs_fd,
        "seconds_gradient_pass": gradient_seconds,
        "seconds_hessian_pass": hessian_seconds,
        "fisher_information_monte_carlo_check": fisher_check,
        "third_order": third,
    })
}

/// With `sigma_w = 0` the Kalman law must be today's independent `additive_normal` records at
/// the exact solution (here the oracle's mean, `P = 0`).
fn zero_diffusion_kalman() -> Value {
    let times = vec![0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
    let sigma_e: f64 = 0.2;
    // `exp(-800)` is 0 in f64: the process covariance is exactly zero.
    let point = [math::ln(1.5), math::ln(0.15), -800.0, math::ln(sigma_e)];
    let law = joint_gaussian(&pk_jets(&point), &times).expect("oracle law");
    let mean: Vec<f64> = law.mean.iter().map(|j| j.v).collect();
    let y: Vec<f64> = mean
        .iter()
        .enumerate()
        .map(|(i, m)| m + 0.1 * (i as f64 - 5.0) / 5.0)
        .collect();
    let kalman = nll_value(Family::Pk, &point, &times, &y);
    let independent: f64 = y
        .iter()
        .zip(&mean)
        .map(|(yi, m)| {
            0.5 * (math::ln(2.0 * std::f64::consts::PI)
                + math::ln(sigma_e * sigma_e)
                + (yi - m) * (yi - m) / (sigma_e * sigma_e))
        })
        .sum();
    json!({
        "design": "pk rich 11 records, sigma_w = exp(-800) = 0",
        "kalman_negative_log_likelihood": kalman,
        "independent_additive_normal_negative_log_likelihood": independent,
        "relative_difference": rel(kalman, independent),
    })
}

fn van_loan_accuracy() -> Value {
    // PK model: the central block's process covariance has a closed form, since the noise enters
    // central only and central does not feed back into depot. Van Loan's block holds
    // `exp(+A' dt)`, whose largest entry grows as `exp(ka dt)`: a fast absorption over a long gap
    // is where it can overflow.
    let k = 0.15;
    let sw2 = 4.0;
    let mut rows = Vec::new();
    for (ka, dt) in [
        (1.5, 0.1),
        (1.5, 1.0),
        (1.5, 4.0),
        (1.5, 12.0),
        (1.5, 24.0),
        (1.5, 48.0),
        (1.5, 96.0),
        (10.0, 24.0),
        (10.0, 48.0),
        (10.0, 70.0),
        (10.0, 72.0),
        (10.0, 96.0),
    ] {
        let point = [math::ln(ka), math::ln(k), math::ln(2.0), math::ln(0.2)];
        let model = pk_model(&plain(&point));
        let exact = sw2 * (1.0 - math::exp(-2.0 * k * dt)) / (2.0 * k);
        let mut row = match van_loan(&model.a, &model.q, dt) {
            Ok(qd) => json!({
                "ka": ka, "dt": dt, "ka_dt": ka * dt,
                "exact_central_variance": exact,
                "van_loan_central_variance": qd[1][1].value,
                "finite": qd[1][1].value.is_finite(),
                "relative_error": rel(qd[1][1].value, exact),
            }),
            Err(error) => json!({"ka": ka, "dt": dt, "ka_dt": ka * dt, "error": error.to_string()}),
        };
        let (qd, doublings) = van_loan_doubling(&model.a, &model.q, dt).expect("doubling");
        row["doubling"] = json!({
            "doublings": doublings,
            "central_variance": qd[1][1].value,
            "relative_error": rel(qd[1][1].value, exact),
        });
        rows.push(row);
    }
    // Noise on both states: the fast depot mode is driven, so Van Loan's growing block is read.
    // The reference is the oracle's covariance function (Kronecker-sum Taylor exponential).
    let mut both = Vec::new();
    for (ka, dt) in [
        (1.5, 24.0),
        (10.0, 12.0),
        (10.0, 24.0),
        (10.0, 48.0),
        (10.0, 70.0),
        (10.0, 72.0),
        (10.0, 96.0),
    ] {
        let constant = |v: f64| Jet3::constant(1, v);
        let oracle_variance = |h: Vec<f64>| {
            let model = LinearSdeJets {
                a: vec![
                    vec![constant(-ka), constant(0.0)],
                    vec![constant(ka), constant(-k)],
                ],
                b: vec![constant(0.0), constant(0.0)],
                q: vec![
                    vec![constant(sw2), constant(0.0)],
                    vec![constant(0.0), constant(sw2)],
                ],
                h,
                measurement_variance: constant(0.0),
                m0: vec![constant(0.0), constant(0.0)],
                p0: vec![
                    vec![constant(0.0), constant(0.0)],
                    vec![constant(0.0), constant(0.0)],
                ],
            };
            joint_gaussian(&model, &[dt]).expect("oracle").covariance[0][0].v
        };
        let depot = oracle_variance(vec![1.0, 0.0]);
        let central = oracle_variance(vec![0.0, 1.0]);
        let a = vec![
            vec![
                ForwardValue::constant(-ka, 0),
                ForwardValue::constant(0.0, 0),
            ],
            vec![ForwardValue::constant(ka, 0), ForwardValue::constant(-k, 0)],
        ];
        let q = vec![
            vec![
                ForwardValue::constant(sw2, 0),
                ForwardValue::constant(0.0, 0),
            ],
            vec![
                ForwardValue::constant(0.0, 0),
                ForwardValue::constant(sw2, 0),
            ],
        ];
        let mut row = match van_loan(&a, &q, dt) {
            Ok(qd) => json!({
                "ka": ka, "dt": dt, "ka_dt": ka * dt,
                "oracle_depot_variance": depot, "van_loan_depot_variance": qd[0][0].value,
                "oracle_central_variance": central, "van_loan_central_variance": qd[1][1].value,
                "finite": qd[0][0].value.is_finite() && qd[1][1].value.is_finite(),
                "depot_relative_error": rel(qd[0][0].value, depot),
                "central_relative_error": rel(qd[1][1].value, central),
            }),
            Err(error) => json!({"ka": ka, "dt": dt, "ka_dt": ka * dt, "error": error.to_string()}),
        };
        let (qd, doublings) = van_loan_doubling(&a, &q, dt).expect("doubling");
        row["doubling"] = json!({
            "doublings": doublings,
            "depot_variance": qd[0][0].value,
            "central_variance": qd[1][1].value,
            "depot_relative_error": rel(qd[0][0].value, depot),
            "central_relative_error": rel(qd[1][1].value, central),
        });
        both.push(row);
    }
    json!({
        "model": "oral one-compartment, k 0.15, sigma_w 2 (central only), ka as given",
        "closed_form": "sigma_w^2 (1 - exp(-2 k dt)) / (2 k)",
        "rows": rows,
        "noise_on_both_states": {
            "model": "same drift, Q = diag(4, 4)",
            "reference": "mantra_reference::sde covariance function at one time",
            "rows": both,
        },
    })
}

// ------------------------------------------------------------------------------------------------
// Section 3: identifiability from the oracle's exact Fisher information.
// ------------------------------------------------------------------------------------------------

fn information_report(family: Family, point: &[f64], times: &[f64]) -> Value {
    let law = joint_gaussian(&family.jets(point), times).expect("oracle law");
    let mean: Vec<f64> = law.mean.iter().map(|j| j.v).collect();
    let fisher = evaluate(&law, &mean).expect("oracle").fisher_information;
    let eigen = symmetric_eigen(&fisher).expect("eigen");
    let largest = eigen.values[0];
    let smallest = *eigen.values.last().unwrap();
    let d = point.len();
    let (sw, se) = (2, 3);
    let pair_corr = -fisher[sw][se] / (fisher[sw][sw] * fisher[se][se]).sqrt();
    let inverse = cholesky(&fisher)
        .ok()
        .and_then(|lower| inverse_from_cholesky(&lower).ok());
    let (full_corr, standard_errors) = match &inverse {
        Some(inv) => (
            json!(inv[sw][se] / (inv[sw][sw] * inv[se][se]).sqrt()),
            json!((0..d).map(|i| inv[i][i].sqrt()).collect::<Vec<_>>()),
        ),
        None => (Value::Null, Value::Null),
    };
    json!({
        "records": times.len(),
        "fisher_information": fisher,
        "eigenvalues": eigen.values,
        "smallest_eigenvector": eigen.vectors.last().unwrap(),
        "condition_number": largest / smallest,
        "smallest_over_largest": smallest / largest,
        "corr_ln_sigma_w_ln_sigma_e_all_estimated": full_corr,
        "corr_ln_sigma_w_ln_sigma_e_others_known": pair_corr,
        "standard_errors_one_subject": standard_errors,
    })
}

fn section_identifiability() -> Value {
    let ou_point = [math::ln(1.0), 1.0, math::ln(0.5), math::ln(0.3)];
    let x0 = 3.0;
    let mut ou_rows = Vec::new();
    for gap in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let times: Vec<f64> = (1..=24).map(|i| gap * i as f64).collect();
        let mut row = information_report(Family::Ou(x0), &ou_point, &times);
        row["gap_times_theta"] = json!(gap);
        ou_rows.push(row);
    }
    let pk_point = [math::ln(1.5), math::ln(0.15), math::ln(2.0), math::ln(0.2)];
    let designs: Vec<(&str, Vec<f64>)> = vec![
        (
            "dense_every_0_25_h_to_24_h",
            (1..=96).map(|i| 0.25 * i as f64).collect(),
        ),
        (
            "rich_11_samples",
            vec![0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0],
        ),
        ("sparse_4_samples", vec![1.0, 4.0, 12.0, 24.0]),
        ("sparse_wide_4_samples_to_48_h", vec![2.0, 12.0, 24.0, 48.0]),
    ];
    let mut pk_rows = Vec::new();
    for (label, times) in designs {
        let mut row = information_report(Family::Pk, &pk_point, &times);
        row["design"] = json!(label);
        pk_rows.push(row);
    }
    for row in &ou_rows {
        println!(
            "OU gap {}: cond {:.3e}, corr(sw, se) all {}, others known {:.3}",
            row["gap_times_theta"],
            row["condition_number"].as_f64().unwrap(),
            row["corr_ln_sigma_w_ln_sigma_e_all_estimated"],
            row["corr_ln_sigma_w_ln_sigma_e_others_known"]
                .as_f64()
                .unwrap()
        );
    }
    for row in &pk_rows {
        println!(
            "PK {}: cond {:.3e}, corr(sw, se) all {}",
            row["design"],
            row["condition_number"].as_f64().unwrap(),
            row["corr_ln_sigma_w_ln_sigma_e_all_estimated"]
        );
    }
    json!({
        "information": "exact expected (Fisher) information of the records' joint Gaussian law, J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS), one subject, no random effects, in the chart coordinates named; from mantra_reference::sde",
        "ou": {
            "coordinates": Family::Ou(x0).coordinates(),
            "truth": {"theta": 1.0, "mu": 1.0, "sigma_w": 0.5, "sigma_e": 0.3, "x0": x0},
            "stationary_variance": 0.125,
            "design": "24 records at gap * (1..24), gap in units of 1/theta",
            "rows": ou_rows,
        },
        "pk": {
            "coordinates": Family::Pk.coordinates(),
            "truth": {"ka": 1.5, "k": 0.15, "sigma_w": 2.0, "sigma_e": 0.2, "dose": PK_DOSE, "v": PK_V},
            "rows": pk_rows,
        },
    })
}

fn main() {
    let start = Instant::now();
    println!("== simulation: orders and thread invariance");
    let orders = section_orders();
    println!("== simulation: bridge invariance");
    let bridge = section_bridge();
    println!("== simulation: zero diffusion");
    let zero = section_zero_diffusion();

    println!("== Kalman likelihood");
    let ou_point = vec![math::ln(1.0), 1.0, math::ln(0.5), math::ln(0.3)];
    let pk_point = vec![math::ln(1.5), math::ln(0.15), math::ln(2.0), math::ln(0.2)];
    let designs = [
        Design {
            label: "ou_gap_0_25".into(),
            family: Family::Ou(3.0),
            point: ou_point.clone(),
            times: (1..=24).map(|i| 0.25 * i as f64).collect(),
        },
        Design {
            label: "ou_gap_2".into(),
            family: Family::Ou(3.0),
            point: ou_point,
            times: (1..=24).map(|i| 2.0 * i as f64).collect(),
        },
        Design {
            label: "pk_rich_11".into(),
            family: Family::Pk,
            point: pk_point.clone(),
            times: vec![0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0],
        },
        Design {
            label: "pk_sparse_wide_to_48".into(),
            family: Family::Pk,
            point: pk_point,
            times: vec![2.0, 12.0, 24.0, 48.0],
        },
    ];
    let likelihood: Vec<Value> = designs
        .iter()
        .map(|design| {
            let replicates = if design.label == "ou_gap_0_25" || design.label == "pk_rich_11" {
                4000
            } else {
                0
            };
            likelihood_checks(design, replicates)
        })
        .collect();
    let zero_diffusion_law = zero_diffusion_kalman();
    println!("{zero_diffusion_law}");
    let van_loan = van_loan_accuracy();
    println!("{van_loan}");

    println!("== identifiability");
    let identifiability = section_identifiability();

    let report = json!({
        "schema": "mantra.spike-report/v0 (issue #22, spike E4, research only)",
        "question": "For dX = f(X, p) dt + G(p) dW observed as y = H X + e: can MANTRA simulate it reproducibly, and score a linear constant-coefficient case exactly with exact derivatives and Fisher information?",
        "seed": SEED,
        "simulation": {
            "scheme": "Euler-Maruyama on a declared solver grid (a fixed base grid refined dyadically); observations are off-grid branch steps that never feed back",
            "streams": "a virtual Brownian tree per driver: one KeyedRng per (seed, replicate, subject, driver, cell); midpoints to the prefix depth from the cell stream in breadth-first order, deeper nodes and off-node times from their own keyed streams",
            "orders": orders,
            "bridge_invariance": bridge,
            "zero_diffusion": zero,
        },
        "likelihood": {
            "name_used_in_spike": "continuous-discrete Kalman innovation likelihood (exact for linear drift, constant diffusion, records linear in the state with additive normal error)",
            "production_prototype": "kalman_nll<T: DualNumber>: mantra_engine::matrix_exponential::expm_generic (Pade 6/6) for exp(A dt) and the affine offset; the process covariance by Van Loan's block exponential on a sub-step with |A| tau <= 1/2, then doublings (a single block exponential over the whole gap fails, see van_loan_accuracy)",
            "oracle": "mantra_reference::sde: the records' joint Gaussian from the mean and covariance functions (augmented and Kronecker-sum Taylor exponentials on Jet3), never a filter",
            "designs": likelihood,
            "zero_diffusion_reduces_to_additive_normal": zero_diffusion_law,
            "van_loan_accuracy": van_loan,
        },
        "identifiability": identifiability,
        "pharmsol": {
            "repository": "https://github.com/LAPKB/pharmsol",
            "commit": "1b57114b4578a23e97399dff008ec650188c313a",
            "version": "0.31.0",
            "license": "GPL-3.0",
            "files_read": ["src/simulator/equation/sde/mod.rs", "src/simulator/equation/sde/em.rs", "src/simulator/equation/sde/native.rs", "src/simulator/equation/sde/tests.rs"],
            "executed": false,
            "not_executed_reason": "building the clone was refused by the session's permission policy; every finding is from reading the source",
        },
        "total_seconds": start.elapsed().as_secs_f64(),
    });
    let dir = "validation/differential_classes/reports";
    fs::create_dir_all(dir).expect("report directory");
    let path = format!("{dir}/sde.json");
    fs::write(
        &path,
        serde_json::to_string_pretty(&report).expect("serialize") + "\n",
    )
    .expect("write report");
    println!("wrote {path} in {:.1} s", start.elapsed().as_secs_f64());
}
