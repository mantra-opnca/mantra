//! The 14 spec §7.5 fixtures (19 concrete entries counting sub-variants),
//! each represented as a piecewise-constant-coefficient **augmented** linear
//! system: every segment's real dynamics `dx/dt = A(p)*x + b(p)` is
//! rewritten as a homogeneous system `dy/dt = Ã(p)*y` on `y = [x; 1]`, so a
//! single matrix-exponential evaluation ([`crate::matrix::expm`]) handles
//! decay, dosing, and infusion segments uniformly — no per-fixture calculus,
//! no eigenvalue decomposition. `Segment::matrix_f64`/`matrix_dual` always
//! return the *already-augmented* `(n+1)x(n+1)` matrix.
//!
//! This file is data (which matrices, which segment boundaries, which
//! observation times) rather than algorithm; the shared `simulate*`
//! functions are the only place the augmented-state mechanism lives.

use crate::matrix::{self, Mat};
use crate::real::{Dual, Real};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FixtureKind {
    Analytical,
    Stress,
}

#[derive(Clone, Copy)]
pub enum Boundary {
    /// Carry the incoming state through unchanged (e.g. an infusion simply
    /// stopping — the dynamics matrix changes but the state doesn't jump).
    None,
    /// Add a schedule/parameter-derived vector to the incoming state (a
    /// dose, or a second simultaneous dose).
    Add(fn(&[f64]) -> Vec<f64>, fn(&[Dual]) -> Vec<Dual>),
    /// Overwrite the incoming state outright (an initial dose from zero, or
    /// an explicit reset to a fixed amount).
    Set(fn(&[f64]) -> Vec<f64>, fn(&[Dual]) -> Vec<Dual>),
}

#[derive(Clone)]
pub struct Segment {
    pub t_start: f64,
    pub t_end: f64,
    /// Already-augmented `(n_state+1)x(n_state+1)` matrix.
    pub matrix_f64: fn(&[f64]) -> Mat<f64>,
    pub matrix_dual: fn(&[Dual]) -> Mat<Dual>,
    pub boundary: Boundary,
}

#[derive(Clone)]
pub struct Fixture {
    pub id: &'static str,
    pub kind: FixtureKind,
    pub description: &'static str,
    pub n_state: usize,
    pub state_names: Vec<&'static str>,
    pub param_names: Vec<&'static str>,
    pub p0: Vec<f64>,
    pub segments: Vec<Segment>,
    pub observation_times: Vec<f64>,
    pub event_boundary_times: Vec<f64>,
    pub tolerance_grid: Vec<f64>,
    pub observed_state_index: usize,
    pub failure_probe: bool,
}

/// Build the `(n+1)x(n+1)` augmented matrix from the real `n x n` dynamics
/// `a` and the `n x 1` constant forcing `b` (zero for a plain decay
/// segment).
fn augment<T: Real>(a: &Mat<T>, b: &[T]) -> Mat<T> {
    let n = a.len();
    let mut out = matrix::zeros::<T>(n + 1);
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i][j].clone();
        }
        out[i][n] = b[i].clone();
    }
    out
}

fn decay_only<T: Real>(a: Mat<T>) -> Mat<T> {
    let n = a.len();
    augment(&a, &vec![T::zero(); n])
}

fn with_forcing<T: Real>(a: Mat<T>, b: Vec<T>) -> Mat<T> {
    augment(&a, &b)
}

fn boundary_apply_f64(boundary: &Boundary, p: &[f64], incoming: &[f64]) -> Vec<f64> {
    match boundary {
        Boundary::None => incoming.to_vec(),
        Boundary::Add(f, _) => {
            let delta = f(p);
            incoming
                .iter()
                .zip(delta.iter())
                .map(|(a, b)| a + b)
                .collect()
        }
        Boundary::Set(f, _) => f(p),
    }
}

fn boundary_apply_dual(boundary: &Boundary, p: &[Dual], incoming: &[Dual]) -> Vec<Dual> {
    match boundary {
        Boundary::None => incoming.to_vec(),
        Boundary::Add(_, f) => {
            let delta = f(p);
            incoming
                .iter()
                .cloned()
                .zip(delta)
                .map(|(a, b)| a + b)
                .collect()
        }
        Boundary::Set(_, f) => f(p),
    }
}

/// Evaluate the (non-augmented) state at time `t` (f64 path): chain every
/// prior segment's boundary + `expm` propagation up to the segment `t`
/// falls in.
pub fn simulate_f64(fixture: &Fixture, p: &[f64], t: f64) -> Vec<f64> {
    let n = fixture.n_state;
    let mut state = vec![0.0; n];
    for seg in &fixture.segments {
        let incoming = boundary_apply_f64(&seg.boundary, p, &state);
        let mut y0 = incoming;
        y0.push(1.0);
        let seg_end = seg.t_end.min(t.max(seg.t_start));
        let dt = (seg_end - seg.t_start).max(0.0);
        let a = (seg.matrix_f64)(p);
        let m = matrix::expm(&a, dt);
        let y1 = matrix::matvec(&m, &y0);
        state = y1[..n].to_vec();
        if t <= seg.t_end {
            break;
        }
    }
    state
}

/// Same as [`simulate_f64`] but generic over [`Dual`], giving exact
/// parameter derivatives of the closed-form trajectory for free.
pub fn simulate_dual(fixture: &Fixture, p: &[Dual], t: f64) -> Vec<Dual> {
    let n = fixture.n_state;
    let n_params = p.first().map(|d| d.grad.len()).unwrap_or(0);
    let zero = || Dual::variable(0.0, vec![0.0; n_params]);
    let mut state: Vec<Dual> = (0..n).map(|_| zero()).collect();
    for seg in &fixture.segments {
        let incoming = boundary_apply_dual(&seg.boundary, p, &state);
        let mut y0 = incoming;
        y0.push(Dual::variable(1.0, vec![0.0; n_params]));
        let seg_end = seg.t_end.min(t.max(seg.t_start));
        let dt = (seg_end - seg.t_start).max(0.0);
        let a = (seg.matrix_dual)(p);
        let m = matrix::expm(&a, Dual::constant(dt));
        let y1 = matrix::matvec(&m, &y0);
        state = y1[..n].to_vec();
        if t <= seg.t_end {
            break;
        }
    }
    state
}

/// The augmented (length `n_state+1`) initial state diffsol should integrate
/// *each* segment from, computed purely from the independent oracle (never
/// from a prior diffsol run) — this isolates "does diffsol's stepper match
/// the closed form given the same starting point" from any cross-segment
/// error accumulation. One entry per segment, in order.
pub fn segment_starts_f64(fixture: &Fixture, p: &[f64]) -> Vec<Vec<f64>> {
    let n = fixture.n_state;
    let mut state = vec![0.0; n];
    let mut starts = Vec::with_capacity(fixture.segments.len());
    for seg in &fixture.segments {
        let incoming = boundary_apply_f64(&seg.boundary, p, &state);
        let mut y0 = incoming.clone();
        y0.push(1.0);
        starts.push(y0.clone());
        let dt = seg.t_end - seg.t_start;
        let a = (seg.matrix_f64)(p);
        let m = matrix::expm(&a, dt);
        let y1 = matrix::matvec(&m, &y0);
        state = y1[..n].to_vec();
    }
    starts
}

/// Same as [`segment_starts_f64`] but carrying exact parameter derivatives.
pub fn segment_starts_dual(fixture: &Fixture, p: &[Dual]) -> Vec<Vec<Dual>> {
    let n = fixture.n_state;
    let n_params = p.first().map(|d| d.grad.len()).unwrap_or(0);
    let zero = || Dual::variable(0.0, vec![0.0; n_params]);
    let mut state: Vec<Dual> = (0..n).map(|_| zero()).collect();
    let mut starts = Vec::with_capacity(fixture.segments.len());
    for seg in &fixture.segments {
        let incoming = boundary_apply_dual(&seg.boundary, p, &state);
        let mut y0 = incoming.clone();
        y0.push(Dual::variable(1.0, vec![0.0; n_params]));
        starts.push(y0.clone());
        let dt = seg.t_end - seg.t_start;
        let a = (seg.matrix_dual)(p);
        let m = matrix::expm(&a, Dual::constant(dt));
        let y1 = matrix::matvec(&m, &y0);
        state = y1[..n].to_vec();
    }
    starts
}

pub fn observed_f64(fixture: &Fixture, p: &[f64], t: f64) -> f64 {
    simulate_f64(fixture, p, t)[fixture.observed_state_index]
}

pub fn observed_dual(fixture: &Fixture, p: &[Dual], t: f64) -> Dual {
    simulate_dual(fixture, p, t)[fixture.observed_state_index].clone()
}

pub fn tolerance_grid() -> Vec<f64> {
    vec![1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
}

fn zero1_f64(_p: &[f64]) -> Vec<f64> {
    vec![0.0]
}
fn zero1_dual(_p: &[Dual]) -> Vec<Dual> {
    vec![Dual::constant(0.0)]
}

// =======================================================================
// Fixture 1: one-compartment IV bolus
// =======================================================================

fn f1_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    let k = p[0].clone().div(p[1].clone()); // CL/V
    decay_only(vec![vec![-k]])
}
fn f1_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[2]]
}
fn f1_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[2].clone()]
}

pub fn fixture_one_compartment_iv_bolus() -> Fixture {
    Fixture {
        id: "one_compartment_iv_bolus",
        kind: FixtureKind::Analytical,
        description: "dA/dt = -k*A, k=CL/V; single bolus dose at t=0.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Dose"],
        p0: vec![3.5, 35.0, 500.0],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 24.0,
            matrix_f64: |p| f1_dynamics(p),
            matrix_dual: |p| f1_dynamics(p),
            boundary: Boundary::Set(f1_dose_f64, f1_dose_dual),
        }],
        observation_times: vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 2: one-compartment constant infusion including infusion stop
// =======================================================================

fn f2_decay<T: Real>(p: &[T]) -> Mat<T> {
    let k = p[0].clone().div(p[1].clone()); // CL/V
    decay_only(vec![vec![-k]])
}
fn f2_infusion<T: Real>(p: &[T]) -> Mat<T> {
    let k = p[0].clone().div(p[1].clone());
    with_forcing(vec![vec![-k]], vec![p[2].clone()]) // Rate
}

pub fn fixture_one_compartment_infusion() -> Fixture {
    let t_inf = 2.0;
    Fixture {
        id: "one_compartment_infusion_with_stop",
        kind: FixtureKind::Analytical,
        description: "Constant-rate infusion on [0, T_inf], then decay; boundary check at T_inf.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Rate"],
        p0: vec![3.5, 35.0, 100.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: t_inf,
                matrix_f64: |p| f2_infusion(p),
                matrix_dual: |p| f2_infusion(p),
                boundary: Boundary::Set(zero1_f64, zero1_dual),
            },
            Segment {
                t_start: t_inf,
                t_end: 12.0,
                matrix_f64: |p| f2_decay(p),
                matrix_dual: |p| f2_decay(p),
                boundary: Boundary::None,
            },
        ],
        observation_times: vec![
            0.5,
            1.0,
            t_inf - 1e-6,
            t_inf,
            t_inf + 1e-6,
            3.0,
            4.0,
            8.0,
            12.0,
        ],
        event_boundary_times: vec![t_inf],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 3: one-compartment first-order oral absorption (+ singular Ka=k)
// =======================================================================

fn f3_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    let ka = p[2].clone();
    let k = p[0].clone().div(p[1].clone());
    decay_only(vec![vec![-ka.clone(), T::zero()], vec![ka, -k]])
}
fn f3_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[3], 0.0]
}
fn f3_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[3].clone(), Dual::constant(0.0)]
}

fn fixture_one_compartment_oral_with(id: &'static str, ka: f64) -> Fixture {
    Fixture {
        id,
        kind: FixtureKind::Analytical,
        description: "Bateman-form oral absorption: gut -> central, dA_gut/dt = -Ka*A_gut.",
        n_state: 2,
        state_names: vec!["gut", "central"],
        param_names: vec!["CL", "V", "Ka", "Dose"],
        p0: vec![3.5, 35.0, ka, 500.0],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 24.0,
            matrix_f64: |p| f3_dynamics(p),
            matrix_dual: |p| f3_dynamics(p),
            boundary: Boundary::Set(f3_dose_f64, f3_dose_dual),
        }],
        observation_times: vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 1,
        failure_probe: false,
    }
}

pub fn fixture_one_compartment_oral() -> Fixture {
    fixture_one_compartment_oral_with("one_compartment_oral", 1.0)
}

/// `Ka == CL/V` exactly — the removable-singularity branch already handled
/// specially in production's closed-form kernel (`crates/mantra-engine`);
/// here it's just a numerically near-degenerate pair of eigenvalues, no
/// special-casing needed since `expm` never divides by `Ka - k`.
pub fn fixture_one_compartment_oral_singular() -> Fixture {
    fixture_one_compartment_oral_with("one_compartment_oral_singular", 0.1)
}

// =======================================================================
// Fixture 4: repeated dosing and steady state
// =======================================================================

pub fn fixture_repeated_dosing_steady_state() -> Fixture {
    let tau = 12.0;
    let n_doses = 8;
    let mut segments = Vec::new();
    for i in 0..n_doses {
        segments.push(Segment {
            t_start: i as f64 * tau,
            t_end: (i as f64 + 1.0) * tau,
            matrix_f64: |p| f1_dynamics(p),
            matrix_dual: |p| f1_dynamics(p),
            boundary: Boundary::Add(f1_dose_f64, f1_dose_dual),
        });
    }
    let mut observation_times = Vec::new();
    for i in 1..=n_doses {
        observation_times.push(i as f64 * tau - 1e-6); // trough just before next dose
    }
    observation_times.extend([
        (n_doses - 1) as f64 * tau + 1.0,
        (n_doses - 1) as f64 * tau + 6.0,
        n_doses as f64 * tau - 1e-6,
    ]);
    Fixture {
        id: "repeated_dosing_steady_state",
        kind: FixtureKind::Analytical,
        description: "8 doses at tau=12h superposed via repeated Add boundaries.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Dose"],
        p0: vec![3.5, 35.0, 500.0],
        segments,
        observation_times,
        event_boundary_times: (0..n_doses).map(|i| i as f64 * tau).collect(),
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

/// Closed-form steady-state trough (independent cross-check of the
/// segmented superposition's limiting behavior, not itself the primary
/// oracle): `A_ss_trough = Dose*exp(-k*tau)/(1-exp(-k*tau))`.
pub fn steady_state_trough(cl: f64, v: f64, dose: f64, tau: f64) -> f64 {
    let k = cl / v;
    dose * (-k * tau).exp() / (1.0 - (-k * tau).exp())
}

// =======================================================================
// Fixture 5: two-compartment IV bolus and oral
// =======================================================================

fn two_cpt_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    // p = [CL, V1, Q, V2, ...]
    let k10 = p[0].clone().div(p[1].clone());
    let k12 = p[2].clone().div(p[1].clone());
    let k21 = p[2].clone().div(p[3].clone());
    decay_only(vec![
        vec![-(k10 + k12.clone()), k21.clone()],
        vec![k12, -k21],
    ])
}
fn f5a_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[4], 0.0]
}
fn f5a_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[4].clone(), Dual::constant(0.0)]
}

pub fn fixture_two_compartment_iv_bolus() -> Fixture {
    Fixture {
        id: "two_compartment_iv_bolus",
        kind: FixtureKind::Analytical,
        description: "General (non-symmetric, k12 != k21) two-compartment IV bolus.",
        n_state: 2,
        state_names: vec!["central", "peripheral"],
        param_names: vec!["CL", "V1", "Q", "V2", "Dose"],
        p0: vec![3.5, 20.0, 2.0, 50.0, 500.0],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 48.0,
            matrix_f64: |p| two_cpt_dynamics(p),
            matrix_dual: |p| two_cpt_dynamics(p),
            boundary: Boundary::Set(f5a_dose_f64, f5a_dose_dual),
        }],
        observation_times: vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

fn two_cpt_oral_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    // p = [CL, V1, Q, V2, Ka, ...]
    let k10 = p[0].clone().div(p[1].clone());
    let k12 = p[2].clone().div(p[1].clone());
    let k21 = p[2].clone().div(p[3].clone());
    let ka = p[4].clone();
    decay_only(vec![
        vec![-ka.clone(), T::zero(), T::zero()],
        vec![ka, -(k10 + k12.clone()), k21.clone()],
        vec![T::zero(), k12, -k21],
    ])
}
fn f5b_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[5], 0.0, 0.0]
}
fn f5b_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[5].clone(), Dual::constant(0.0), Dual::constant(0.0)]
}

pub fn fixture_two_compartment_oral() -> Fixture {
    Fixture {
        id: "two_compartment_oral",
        kind: FixtureKind::Analytical,
        description: "Gut -> central/peripheral two-compartment oral absorption (3-state).",
        n_state: 3,
        state_names: vec!["gut", "central", "peripheral"],
        param_names: vec!["CL", "V1", "Q", "V2", "Ka", "Dose"],
        p0: vec![3.5, 20.0, 2.0, 50.0, 1.0, 500.0],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 48.0,
            matrix_f64: |p| two_cpt_oral_dynamics(p),
            matrix_dual: |p| two_cpt_oral_dynamics(p),
            boundary: Boundary::Set(f5b_dose_f64, f5b_dose_dual),
        }],
        observation_times: vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 1,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 6: mass conservation (two-compartment, zero elimination)
// =======================================================================

pub fn fixture_two_compartment_mass_conservation() -> Fixture {
    let mut fx = fixture_two_compartment_iv_bolus();
    fx.id = "two_compartment_mass_conservation";
    fx.description = "Two-compartment system with CL=0: A1(t)+A2(t) must equal the dose exactly.";
    fx.p0[0] = 0.0; // CL = 0 -> k10 = 0, no elimination
    fx
}

// =======================================================================
// Fixture 7: state resets and simultaneous inputs
// =======================================================================

fn f7_reset_f64(p: &[f64]) -> Vec<f64> {
    vec![p[3]] // fixed reset amount (a 4th "parameter" used only as a schedule constant)
}
fn f7_reset_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[3].clone()]
}

pub fn fixture_state_reset() -> Fixture {
    Fixture {
        id: "state_reset",
        kind: FixtureKind::Analytical,
        description:
            "Bolus at t=0, then an explicit reset (Set, not Add) to a fixed amount at t=6.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Dose", "ResetAmount"],
        p0: vec![3.5, 35.0, 500.0, 50.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: 6.0,
                matrix_f64: |p| f1_dynamics(p),
                matrix_dual: |p| f1_dynamics(p),
                boundary: Boundary::Set(f1_dose_f64, f1_dose_dual),
            },
            Segment {
                t_start: 6.0,
                t_end: 12.0,
                matrix_f64: |p| f1_dynamics(p),
                matrix_dual: |p| f1_dynamics(p),
                boundary: Boundary::Set(f7_reset_f64, f7_reset_dual),
            },
        ],
        observation_times: vec![1.0, 3.0, 6.0 - 1e-6, 6.0, 6.0 + 1e-6, 8.0, 12.0],
        event_boundary_times: vec![0.0, 6.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

fn f7b_simultaneous_f64(p: &[f64]) -> Vec<f64> {
    vec![p[5], p[6]] // simultaneous bolus into central AND peripheral at the same instant
}
fn f7b_simultaneous_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[5].clone(), p[6].clone()]
}

pub fn fixture_simultaneous_inputs() -> Fixture {
    Fixture {
        id: "simultaneous_inputs",
        kind: FixtureKind::Analytical,
        description: "Two independent, non-conflicting simultaneous boluses (central + peripheral) at t=6; exact superposition.",
        n_state: 2,
        state_names: vec!["central", "peripheral"],
        param_names: vec!["CL", "V1", "Q", "V2", "Dose", "SecondDoseCentral", "SecondDosePeripheral"],
        p0: vec![3.5, 20.0, 2.0, 50.0, 500.0, 200.0, 300.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: 6.0,
                matrix_f64: |p| two_cpt_dynamics(p),
                matrix_dual: |p| two_cpt_dynamics(p),
                boundary: Boundary::Set(f5a_dose_f64, f5a_dose_dual),
            },
            Segment {
                t_start: 6.0,
                t_end: 12.0,
                matrix_f64: |p| two_cpt_dynamics(p),
                matrix_dual: |p| two_cpt_dynamics(p),
                boundary: Boundary::Add(f7b_simultaneous_f64, f7b_simultaneous_dual),
            },
        ],
        observation_times: vec![1.0, 3.0, 6.0 - 1e-6, 6.0, 6.0 + 1e-6, 8.0, 12.0],
        event_boundary_times: vec![0.0, 6.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 8: stiff linear turnover (NOT nonlinear TMDD — see README)
// =======================================================================

fn f8_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    let k_fast = p[0].clone();
    let k_slow = p[1].clone();
    decay_only(vec![
        vec![-k_fast, T::zero()],
        vec![k_slow.clone(), -k_slow],
    ])
}
fn f8_init_f64(_p: &[f64]) -> Vec<f64> {
    vec![1.0, 0.0]
}
fn f8_init_dual(_p: &[Dual]) -> Vec<Dual> {
    vec![Dual::constant(1.0), Dual::constant(0.0)]
}

pub fn fixture_stiff_linear_turnover() -> Fixture {
    Fixture {
        id: "stiff_linear_turnover",
        kind: FixtureKind::Stress,
        description: "Linear turnover system engineered for a 1e5 fast/slow eigenvalue ratio. \
                       NOT nonlinear TMDD: a nonlinear system has no closed-form oracle without \
                       importing a third numerical tool as ground truth, which this spike's \
                       independent-oracle discipline rules out; filed as an explicit follow-up.",
        n_state: 2,
        state_names: vec!["fast_aux", "response"],
        param_names: vec!["k_fast", "k_slow"],
        p0: vec![1.0e4, 0.1],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 100.0,
            matrix_f64: |p| f8_dynamics(p),
            matrix_dual: |p| f8_dynamics(p),
            boundary: Boundary::Set(f8_init_f64, f8_init_dual),
        }],
        observation_times: vec![1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 50.0, 100.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 1,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 9: parameters spanning several orders of magnitude
// =======================================================================

fn fixture_two_compartment_scaled(id: &'static str, cl_scale: f64) -> Fixture {
    let mut fx = fixture_two_compartment_iv_bolus();
    fx.id = id;
    fx.description = "Two-compartment IV bolus with CL scaled by several orders of magnitude.";
    fx.p0[0] *= cl_scale;
    fx
}

pub fn fixture_parameter_scale_small() -> Fixture {
    fixture_two_compartment_scaled("two_compartment_scale_small", 1e-3)
}
pub fn fixture_parameter_scale_nominal() -> Fixture {
    fixture_two_compartment_scaled("two_compartment_scale_nominal", 1.0)
}
pub fn fixture_parameter_scale_large() -> Fixture {
    fixture_two_compartment_scaled("two_compartment_scale_large", 1e3)
}

// =======================================================================
// Fixture 10: very short infusions and closely spaced events
// =======================================================================

fn f10_extra_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[3]] // extra closely-spaced dose amount
}
fn f10_extra_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[3].clone()]
}

pub fn fixture_short_infusion_closely_spaced_events() -> Fixture {
    let t_inf = 1e-3;
    let second_dose_at = t_inf + 1e-6;
    Fixture {
        id: "short_infusion_closely_spaced_events",
        kind: FixtureKind::Stress,
        description: "1e-3h infusion followed by a second bolus 1e-6h after infusion stop.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Rate", "SecondDose"],
        p0: vec![3.5, 35.0, 100.0, 50.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: t_inf,
                matrix_f64: |p| f2_infusion(p),
                matrix_dual: |p| f2_infusion(p),
                boundary: Boundary::Set(zero1_f64, zero1_dual),
            },
            Segment {
                t_start: t_inf,
                t_end: second_dose_at,
                matrix_f64: |p| f2_decay(p),
                matrix_dual: |p| f2_decay(p),
                boundary: Boundary::None,
            },
            Segment {
                t_start: second_dose_at,
                t_end: 12.0,
                matrix_f64: |p| f2_decay(p),
                matrix_dual: |p| f2_decay(p),
                boundary: Boundary::Add(f10_extra_dose_f64, f10_extra_dose_dual),
            },
        ],
        observation_times: vec![
            t_inf / 2.0,
            t_inf,
            second_dose_at,
            second_dose_at + 1e-6,
            1.0,
            4.0,
            12.0,
        ],
        event_boundary_times: vec![t_inf, second_dose_at],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 11: long follow-up with near-zero states
// =======================================================================

pub fn fixture_long_followup_near_zero() -> Fixture {
    let mut fx = fixture_one_compartment_iv_bolus();
    fx.id = "long_followup_near_zero";
    fx.description =
        "Same bolus decay extended to 300h (~30 half-lives, well below 1e-6 relative).";
    fx.segments[0].t_end = 300.0;
    fx.observation_times = vec![24.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0];
    fx.event_boundary_times = vec![0.0];
    fx
}

// =======================================================================
// Fixture 12: time-varying covariate discontinuity
// =======================================================================

fn f12_seg1<T: Real>(p: &[T]) -> Mat<T> {
    // p = [CL_a, CL_b, V1, Q, V2, Dose]
    let reordered = [p[0].clone(), p[2].clone(), p[3].clone(), p[4].clone()];
    two_cpt_dynamics(&reordered)
}
fn f12_seg2<T: Real>(p: &[T]) -> Mat<T> {
    let reordered = [p[1].clone(), p[2].clone(), p[3].clone(), p[4].clone()];
    two_cpt_dynamics(&reordered)
}
fn f12_dose_f64(p: &[f64]) -> Vec<f64> {
    vec![p[5], 0.0]
}
fn f12_dose_dual(p: &[Dual]) -> Vec<Dual> {
    vec![p[5].clone(), Dual::constant(0.0)]
}

pub fn fixture_time_varying_covariate_discontinuity() -> Fixture {
    let t_break = 12.0;
    Fixture {
        id: "time_varying_covariate_discontinuity",
        kind: FixtureKind::Stress,
        description: "CL steps from CL_a to CL_b at t=12h; state carries through continuously, only the matrix changes.",
        n_state: 2,
        state_names: vec!["central", "peripheral"],
        param_names: vec!["CL_a", "CL_b", "V1", "Q", "V2", "Dose"],
        p0: vec![3.5, 10.5, 20.0, 2.0, 50.0, 500.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: t_break,
                matrix_f64: |p| f12_seg1(p),
                matrix_dual: |p| f12_seg1(p),
                boundary: Boundary::Set(f12_dose_f64, f12_dose_dual),
            },
            Segment {
                t_start: t_break,
                t_end: 24.0,
                matrix_f64: |p| f12_seg2(p),
                matrix_dual: |p| f12_seg2(p),
                boundary: Boundary::None,
            },
        ],
        observation_times: vec![1.0, 4.0, 8.0, t_break - 1e-6, t_break, t_break + 1e-6, 16.0, 24.0],
        event_boundary_times: vec![t_break],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 13: observation times immediately adjacent to dose events
// =======================================================================

pub fn fixture_observation_adjacent_to_dose() -> Fixture {
    Fixture {
        id: "observation_adjacent_to_dose",
        kind: FixtureKind::Stress,
        description: "A second (additive) dose at t=6h with observations at t=6 +/- 1e-9h.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Dose"],
        p0: vec![3.5, 35.0, 500.0],
        segments: vec![
            Segment {
                t_start: 0.0,
                t_end: 6.0,
                matrix_f64: |p| f1_dynamics(p),
                matrix_dual: |p| f1_dynamics(p),
                boundary: Boundary::Set(f1_dose_f64, f1_dose_dual),
            },
            Segment {
                t_start: 6.0,
                t_end: 12.0,
                matrix_f64: |p| f1_dynamics(p),
                matrix_dual: |p| f1_dynamics(p),
                boundary: Boundary::Add(f1_dose_f64, f1_dose_dual),
            },
        ],
        observation_times: vec![6.0 - 1e-9, 6.0, 6.0 + 1e-9, 6.0 + 1e-3, 12.0],
        event_boundary_times: vec![6.0],
        tolerance_grid: tolerance_grid(),
        observed_state_index: 0,
        failure_probe: false,
    }
}

// =======================================================================
// Fixture 14: solver failure and retry behavior (qualitative capability probes)
// =======================================================================

pub fn fixture_failure_probe_impossible_tolerance() -> Fixture {
    let mut fx = fixture_stiff_linear_turnover();
    fx.id = "failure_probe_impossible_tolerance";
    fx.description = "Stiff turnover system probed at rtol=1e-16 (below f64 precision) to observe failure signaling.";
    fx.failure_probe = true;
    fx.tolerance_grid = vec![1e-16];
    fx
}

fn f14b_dynamics<T: Real>(p: &[T]) -> Mat<T> {
    // Deliberately degenerate: V = 0 makes k = CL/V infinite/NaN.
    let k = p[0].clone().div(p[1].clone());
    decay_only(vec![vec![-k]])
}

pub fn fixture_failure_probe_degenerate_parameter() -> Fixture {
    Fixture {
        id: "failure_probe_degenerate_parameter",
        kind: FixtureKind::Stress,
        description: "V=0 (degenerate volume of distribution) makes k=CL/V infinite; probes whether construction/solve surfaces a typed error, NaN, or a panic.",
        n_state: 1,
        state_names: vec!["central"],
        param_names: vec!["CL", "V", "Dose"],
        p0: vec![3.5, 0.0, 500.0],
        segments: vec![Segment {
            t_start: 0.0,
            t_end: 1.0,
            matrix_f64: |p| f14b_dynamics(p),
            matrix_dual: |p| f14b_dynamics(p),
            boundary: Boundary::Set(f1_dose_f64, f1_dose_dual),
        }],
        observation_times: vec![0.5, 1.0],
        event_boundary_times: vec![0.0],
        tolerance_grid: vec![1e-6],
        observed_state_index: 0,
        failure_probe: true,
    }
}

pub fn all_fixtures() -> Vec<Fixture> {
    vec![
        fixture_one_compartment_iv_bolus(),
        fixture_one_compartment_infusion(),
        fixture_one_compartment_oral(),
        fixture_one_compartment_oral_singular(),
        fixture_repeated_dosing_steady_state(),
        fixture_two_compartment_iv_bolus(),
        fixture_two_compartment_oral(),
        fixture_two_compartment_mass_conservation(),
        fixture_state_reset(),
        fixture_simultaneous_inputs(),
        fixture_stiff_linear_turnover(),
        fixture_parameter_scale_small(),
        fixture_parameter_scale_nominal(),
        fixture_parameter_scale_large(),
        fixture_short_infusion_closely_spaced_events(),
        fixture_long_followup_near_zero(),
        fixture_time_varying_covariate_discontinuity(),
        fixture_observation_adjacent_to_dose(),
        fixture_failure_probe_impossible_tolerance(),
        fixture_failure_probe_degenerate_parameter(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bolus_matches_textbook_formula() {
        let fx = fixture_one_compartment_iv_bolus();
        let k = fx.p0[0] / fx.p0[1];
        for &t in &fx.observation_times {
            let got = observed_f64(&fx, &fx.p0, t);
            let expected = fx.p0[2] * (-k * t).exp();
            assert!((got - expected).abs() < 1e-9, "t={t}: {got} vs {expected}");
        }
    }

    #[test]
    fn mass_conservation_holds_exactly() {
        let fx = fixture_two_compartment_mass_conservation();
        for &t in &fx.observation_times {
            let state = simulate_f64(&fx, &fx.p0, t);
            let total: f64 = state.iter().sum();
            assert!((total - fx.p0[4]).abs() < 1e-6, "t={t}: total={total}");
        }
    }

    #[test]
    fn dual_gradient_matches_finite_difference_for_bolus() {
        let fx = fixture_one_compartment_iv_bolus();
        let t = 4.0;
        let p_dual: Vec<Dual> = fx
            .p0
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let mut g = vec![0.0; fx.p0.len()];
                g[i] = 1.0;
                Dual::variable(v, g)
            })
            .collect();
        let y = observed_dual(&fx, &p_dual, t);
        let h = 1e-5;
        for i in 0..fx.p0.len() {
            let mut p_plus = fx.p0.clone();
            p_plus[i] += h;
            let mut p_minus = fx.p0.clone();
            p_minus[i] -= h;
            let f_plus = observed_f64(&fx, &p_plus, t);
            let f_minus = observed_f64(&fx, &p_minus, t);
            let fd = (f_plus - f_minus) / (2.0 * h);
            assert!(
                (y.grad[i] - fd).abs() < 1e-4,
                "param {i}: exact={} fd={}",
                y.grad[i],
                fd
            );
        }
    }

    /// Independent second check of the two-compartment matrix, using the
    /// classic biexponential (alpha/beta hybrid-rate-constant) formula
    /// instead of `expm` — a different algorithm (quadratic formula +
    /// partial fractions) arriving at the same trajectory.
    #[test]
    fn two_compartment_iv_bolus_matches_classic_biexponential_formula() {
        let fx = fixture_two_compartment_iv_bolus();
        let [cl, v1, q, v2, dose] = [fx.p0[0], fx.p0[1], fx.p0[2], fx.p0[3], fx.p0[4]];
        let k10 = cl / v1;
        let k12 = q / v1;
        let k21 = q / v2;
        let sum = k10 + k12 + k21;
        let disc = (sum * sum - 4.0 * k10 * k21).sqrt();
        let alpha = (sum + disc) / 2.0;
        let beta = (sum - disc) / 2.0;
        for &t in &fx.observation_times {
            let expected = dose * (alpha - k21) / (alpha - beta) * (-alpha * t).exp()
                + dose * (k21 - beta) / (alpha - beta) * (-beta * t).exp();
            let got = observed_f64(&fx, &fx.p0, t);
            let rel = (got - expected).abs() / expected.abs().max(1e-12);
            assert!(rel < 1e-9, "t={t}: expm={got} biexponential={expected}");
        }
    }

    /// Steady-state trough closed form vs. the 8-dose segmented
    /// superposition's final trough (converges as doses accumulate).
    #[test]
    fn repeated_dosing_trough_approaches_steady_state_closed_form() {
        let fx = fixture_repeated_dosing_steady_state();
        let tau = 12.0;
        let last_trough_time = 8.0 * tau - 1e-6;
        let got = observed_f64(&fx, &fx.p0, last_trough_time);
        let expected = steady_state_trough(fx.p0[0], fx.p0[1], fx.p0[2], tau);
        // 8 doses at k=0.1/h, tau=12h is already within ~1e-4 of the
        // infinite-dose limit (exp(-k*tau) ~= 0.30 per interval).
        assert!(
            (got - expected).abs() / expected < 1e-3,
            "got={got} steady_state={expected}"
        );
    }

    #[test]
    fn dual_gradient_matches_finite_difference_for_two_compartment_oral() {
        let fx = fixture_two_compartment_oral();
        let t = 6.0;
        let p_dual: Vec<Dual> = fx
            .p0
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let mut g = vec![0.0; fx.p0.len()];
                g[i] = 1.0;
                Dual::variable(v, g)
            })
            .collect();
        let y = observed_dual(&fx, &p_dual, t);
        let h = 1e-5;
        for i in 0..fx.p0.len() {
            let mut p_plus = fx.p0.clone();
            p_plus[i] += h;
            let mut p_minus = fx.p0.clone();
            p_minus[i] -= h;
            let fd = (observed_f64(&fx, &p_plus, t) - observed_f64(&fx, &p_minus, t)) / (2.0 * h);
            assert!(
                (y.grad[i] - fd).abs() < 1e-3,
                "param {i}: exact={} fd={}",
                y.grad[i],
                fd
            );
        }
    }

    #[test]
    fn all_fixtures_evaluate_without_panicking_except_degenerate_probe() {
        for fx in all_fixtures() {
            if fx.id == "failure_probe_degenerate_parameter" {
                continue;
            }
            for &t in &fx.observation_times {
                let state = simulate_f64(&fx, &fx.p0, t);
                assert_eq!(state.len(), fx.n_state, "fixture {}", fx.id);
            }
        }
    }
}
