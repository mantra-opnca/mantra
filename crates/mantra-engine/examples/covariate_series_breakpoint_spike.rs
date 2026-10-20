//! Research spike for issue #60 Stage 2, not a scientific-invariant gate: not wired into `just
//! validation`. Answers the one question a spike needs to answer before Stage 2 touches
//! production `ode.rs`/`dose_events.rs`: does treating a series-change record as a **pure
//! coefficient-recompute boundary** — the ODE state carries across unchanged (no jump, unlike a
//! dose or a `Reset`), only the covariate-dependent individual parameter is re-evaluated against
//! the new declared value before the next segment starts — produce the *exact* piecewise value
//! and the *exact* total derivative with respect to a fixed effect the covariate-dependent
//! parameter reads?
//!
//! This is not a new numerical claim about per-segment solving itself: `solve_ode_segment`'s own
//! doc comment already asserts diffsol "only ever integrates one smooth segment at a time, seeded
//! from an already-known `(y0, dy0/dp)`" (`validation/solver-spike/README.md`), and every existing
//! boundary kind (dose amount, infusion rate on/off, `Reset`) already reseeds the next segment
//! from the previous segment's exact end state this way. What's new here is a boundary whose
//! *only* effect is "recompute a coefficient from freshly-resolved data", with the state itself
//! perfectly continuous across it — closer to "nothing happens to the state" than to a `Reset`.
//! `mantra_model::ForwardValue` (the actual production first-order forward-mode dual type
//! `individual_parameters`/closed-form kernels use) drives both segments here, so this exercises
//! the real dual arithmetic, not a hand-rolled stand-in.
//!
//! ## Method
//!
//! A one-compartment IV-bolus system with allometric clearance scaling,
//! `CL(WT) = CL_pop * (WT/70)^theta`, `dy/dt = -(CL/V) y`, has the closed-form segment solution
//! `y(t1) = y(t0) * exp(-(CL/V)(t1-t0))`. A subject's weight changes once, from `WT1` to `WT2`, at
//! `t_break` strictly inside `[0, t_end]` — the series-change breakpoint under test. Three
//! independent computations of the same quantity, `y(t_end)` and its gradient with respect to
//! `[CL_pop, V, theta]`, are cross-checked against each other:
//!
//! 1. **Method under test** (`Case::segmented_forward_value`): two `ForwardValue`-typed
//!    closed-form segment solves, `y1 = f(y0, CL(WT1), V, t_break)` then `y2 = f(y1, CL(WT2), V,
//!    t_end - t_break)` — `y1`'s value *and* its `ForwardValue` derivatives feed segment 2's
//!    initial condition unchanged (the "no jump, identity chaining" claim), and `CL` is
//!    recomputed from `WT2` for segment 2. This is exactly the mechanism Stage 2's production
//!    `apply_ode_boundary_effect`/analytical-kernel chaining would need to reproduce.
//! 2. **Independent oracle #1** (`Case::symbolic_gradient`): the composed closed form
//!    `f(CL_pop, V, theta) = y0 * exp(-(CL1*t_break + CL2*(t_end-t_break))/V)` differentiated by
//!    hand (never touching `ForwardValue`/`DualNumber` at all).
//! 3. **Independent oracle #2** (`Case::finite_difference_gradient`): central finite differences
//!    on the same closed-form value function — a numerical check that also cross-validates oracle
//!    #1's hand-derived symbolic formula, independent of both the dual-number mechanism and the
//!    symbolic derivation.
//!
//! A fourth check is a negative control matching the project's "must fail under the plausible
//! wrong implementation" testing philosophy: a naive implementation that resolves the covariate
//! once at `t=0` and never updates it (`Case::monolithic_wrong_value`) is shown to disagree with
//! the correct piecewise value whenever `WT1 != WT2` — demonstrating the breakpoint is doing real
//! work, not a distinction without a difference.
//!
//! Run with `cargo run --release -p mantra-engine --example covariate_series_breakpoint_spike`
//! and commit the regenerated `validation/covariate_series_breakpoint_spike/reports/*.json`
//! whenever the design changes enough to move the numbers.
use mantra_types::math;

use mantra_model::{DualNumber, ForwardValue};
use serde::Serialize;
use std::fs;

const DIM: usize = 3; // [CL_pop, V, theta]
const CL_POP_INDEX: usize = 0;
const V_INDEX: usize = 1;
const THETA_INDEX: usize = 2;
const WT_REF: f64 = 70.0;

fn seed(value: f64, index: usize) -> ForwardValue {
    let mut derivatives = vec![0.0; DIM];
    derivatives[index] = 1.0;
    ForwardValue { value, derivatives }
}

/// One case's ground-truth parameters: a subject dosed `y0` at `t=0` whose weight changes from
/// `wt1` to `wt2` at `t_break`, observed at `t_end`.
struct Case {
    label: &'static str,
    y0: f64,
    cl_pop: f64,
    v: f64,
    theta: f64,
    wt1: f64,
    wt2: f64,
    t_break: f64,
    t_end: f64,
}

impl Case {
    /// `CL_pop * (WT/WT_REF)^theta` as a `ForwardValue` in `[CL_pop, V, theta]` — `WT` is subject
    /// data (a plain `f64`), never itself a dual coordinate, matching how a declared covariate
    /// value is resolved in production (`mantra_engine::covariates::resolve_subject_covariates`).
    fn allometric_clearance(cl_pop: &ForwardValue, theta: &ForwardValue, wt: f64) -> ForwardValue {
        let ratio = wt / WT_REF;
        let power = theta.scale(math::ln(ratio)).exp(); // ratio^theta, dual only in theta
        cl_pop.multiply(&power)
    }

    /// One closed-form one-compartment IV-bolus segment: `y0 * exp(-(CL/V) * dt)`.
    fn segment(y0: &ForwardValue, cl: &ForwardValue, v: &ForwardValue, dt: f64) -> ForwardValue {
        let k = cl.divide(v);
        let decay = k.scale(-dt).exp();
        y0.multiply(&decay)
    }

    /// Method under test: two segments, reseeded at the series-change breakpoint. The covariate
    /// is re-resolved (`wt2` instead of `wt1`) and the individual parameter `CL` recomputed for
    /// segment 2; the state itself (`y1`, `ForwardValue` derivatives included) carries across
    /// unchanged.
    fn segmented_forward_value(&self) -> ForwardValue {
        let cl_pop_fv = seed(self.cl_pop, CL_POP_INDEX);
        let v_fv = seed(self.v, V_INDEX);
        let theta_fv = seed(self.theta, THETA_INDEX);
        let y0_fv = ForwardValue::constant(self.y0, DIM);

        let cl1 = Self::allometric_clearance(&cl_pop_fv, &theta_fv, self.wt1);
        let y1 = Self::segment(&y0_fv, &cl1, &v_fv, self.t_break);

        let cl2 = Self::allometric_clearance(&cl_pop_fv, &theta_fv, self.wt2);
        Self::segment(&y1, &cl2, &v_fv, self.t_end - self.t_break)
    }

    /// Negative control: the plausible wrong implementation that resolves the covariate once at
    /// `t=0` and never re-reads it at the breakpoint (as if the boundary were silently dropped
    /// from the lowered execution stream, which is exactly what happens today before Stage 2).
    fn monolithic_wrong_value(&self) -> f64 {
        let cl = self.cl_pop * math::powf(self.wt1 / WT_REF, self.theta);
        self.y0 * math::exp(-(cl / self.v) * self.t_end)
    }

    fn closed_form_value_at(&self, cl_pop: f64, v: f64, theta: f64) -> f64 {
        let cl1 = cl_pop * math::powf(self.wt1 / WT_REF, theta);
        let cl2 = cl_pop * math::powf(self.wt2 / WT_REF, theta);
        let s = cl1 * self.t_break + cl2 * (self.t_end - self.t_break);
        self.y0 * math::exp(-s / v)
    }

    fn closed_form_value(&self) -> f64 {
        self.closed_form_value_at(self.cl_pop, self.v, self.theta)
    }

    /// Independent oracle #1: hand-derived symbolic gradient of the closed form, never touching
    /// `ForwardValue`/`DualNumber`.
    fn symbolic_gradient(&self) -> [f64; DIM] {
        let dt2 = self.t_end - self.t_break;
        let r1 = self.wt1 / WT_REF;
        let r2 = self.wt2 / WT_REF;
        let r1_theta = math::powf(r1, self.theta);
        let r2_theta = math::powf(r2, self.theta);
        let cl1 = self.cl_pop * r1_theta;
        let cl2 = self.cl_pop * r2_theta;
        let s = cl1 * self.t_break + cl2 * dt2;
        let f = self.y0 * math::exp(-s / self.v);

        let d_s_d_cl_pop = self.t_break * r1_theta + dt2 * r2_theta;
        let d_s_d_theta =
            self.cl_pop * (self.t_break * r1_theta * math::ln(r1) + dt2 * r2_theta * math::ln(r2));

        let mut gradient = [0.0; DIM];
        gradient[CL_POP_INDEX] = f * (-d_s_d_cl_pop / self.v);
        gradient[V_INDEX] = f * (s / (self.v * self.v));
        gradient[THETA_INDEX] = f * (-d_s_d_theta / self.v);
        gradient
    }

    /// Independent oracle #2: central finite differences on the closed form, a numerical check
    /// that also cross-validates oracle #1's symbolic derivation.
    fn finite_difference_gradient(&self) -> [f64; DIM] {
        let params = [self.cl_pop, self.v, self.theta];
        let mut gradient = [0.0; DIM];
        for (index, gradient_component) in gradient.iter_mut().enumerate() {
            let h = params[index].abs().max(1.0) * 1e-6;
            let mut plus = params;
            let mut minus = params;
            plus[index] += h;
            minus[index] -= h;
            let f_plus = self.closed_form_value_at(plus[0], plus[1], plus[2]);
            let f_minus = self.closed_form_value_at(minus[0], minus[1], minus[2]);
            *gradient_component = (f_plus - f_minus) / (2.0 * h);
        }
        gradient
    }
}

fn max_relative_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let denom = x.abs().max(y.abs()).max(1e-12);
            (x - y).abs() / denom
        })
        .fold(0.0, f64::max)
}

#[derive(Serialize)]
struct CaseReport {
    label: String,
    y0: f64,
    cl_pop: f64,
    v: f64,
    theta: f64,
    wt1: f64,
    wt2: f64,
    t_break: f64,
    t_end: f64,
    segmented_forward_value: f64,
    closed_form_value: f64,
    value_relative_error: f64,
    segmented_gradient: [f64; DIM],
    symbolic_gradient: [f64; DIM],
    finite_difference_gradient: [f64; DIM],
    gradient_relative_error_vs_symbolic: f64,
    symbolic_vs_finite_difference_relative_error: f64,
    monolithic_wrong_value: f64,
    monolithic_wrong_value_relative_difference: f64,
}

#[derive(Serialize)]
struct Report {
    description: String,
    cases: Vec<CaseReport>,
    max_value_relative_error: f64,
    max_gradient_relative_error_vs_symbolic: f64,
    max_symbolic_vs_finite_difference_relative_error: f64,
    min_monolithic_wrong_value_relative_difference: f64,
}

fn run_case(case: Case) -> CaseReport {
    let segmented = case.segmented_forward_value();
    let closed_form = case.closed_form_value();
    let symbolic = case.symbolic_gradient();
    let finite_difference = case.finite_difference_gradient();
    let wrong = case.monolithic_wrong_value();

    let value_relative_error = max_relative_error(&[segmented.value], &[closed_form]);
    let gradient_relative_error_vs_symbolic = max_relative_error(&segmented.derivatives, &symbolic);
    let symbolic_vs_finite_difference_relative_error =
        max_relative_error(&symbolic, &finite_difference);
    let monolithic_wrong_value_relative_difference =
        (wrong - closed_form).abs() / closed_form.abs().max(1e-12);

    let mut segmented_gradient = [0.0; DIM];
    segmented_gradient.copy_from_slice(&segmented.derivatives);

    CaseReport {
        label: case.label.to_string(),
        y0: case.y0,
        cl_pop: case.cl_pop,
        v: case.v,
        theta: case.theta,
        wt1: case.wt1,
        wt2: case.wt2,
        t_break: case.t_break,
        t_end: case.t_end,
        segmented_forward_value: segmented.value,
        closed_form_value: closed_form,
        value_relative_error,
        segmented_gradient,
        symbolic_gradient: symbolic,
        finite_difference_gradient: finite_difference,
        gradient_relative_error_vs_symbolic,
        symbolic_vs_finite_difference_relative_error,
        monolithic_wrong_value: wrong,
        monolithic_wrong_value_relative_difference,
    }
}

fn main() {
    let cases = vec![
        run_case(Case {
            label: "baseline",
            y0: 100.0,
            cl_pop: 4.0,
            v: 20.0,
            theta: 0.75,
            wt1: 50.0,
            wt2: 100.0,
            t_break: 0.5,
            t_end: 2.0,
        }),
        run_case(Case {
            label: "late_break",
            y0: 100.0,
            cl_pop: 4.0,
            v: 20.0,
            theta: 0.75,
            wt1: 90.0,
            wt2: 60.0,
            t_break: 1.6,
            t_end: 2.0,
        }),
        run_case(Case {
            label: "early_break",
            y0: 100.0,
            cl_pop: 4.0,
            v: 20.0,
            theta: 0.75,
            wt1: 55.0,
            wt2: 95.0,
            t_break: 0.05,
            t_end: 2.0,
        }),
        run_case(Case {
            label: "small_weight_change",
            y0: 100.0,
            cl_pop: 4.0,
            v: 20.0,
            theta: 0.75,
            wt1: 69.0,
            wt2: 71.0,
            t_break: 1.0,
            t_end: 2.0,
        }),
        run_case(Case {
            label: "negative_theta_like_v",
            y0: 100.0,
            cl_pop: 6.0,
            v: 15.0,
            theta: 0.9,
            wt1: 40.0,
            wt2: 120.0,
            t_break: 0.75,
            t_end: 3.0,
        }),
        run_case(Case {
            label: "long_horizon_three_dose_intervals",
            y0: 250.0,
            cl_pop: 3.5,
            v: 25.0,
            theta: 0.6,
            wt1: 48.0,
            wt2: 88.0,
            t_break: 2.2,
            t_end: 6.0,
        }),
    ];

    let max_value_relative_error = cases
        .iter()
        .map(|c| c.value_relative_error)
        .fold(0.0, f64::max);
    let max_gradient_relative_error_vs_symbolic = cases
        .iter()
        .map(|c| c.gradient_relative_error_vs_symbolic)
        .fold(0.0, f64::max);
    let max_symbolic_vs_finite_difference_relative_error = cases
        .iter()
        .map(|c| c.symbolic_vs_finite_difference_relative_error)
        .fold(0.0, f64::max);
    let min_monolithic_wrong_value_relative_difference = cases
        .iter()
        .map(|c| c.monolithic_wrong_value_relative_difference)
        .fold(f64::INFINITY, f64::min);

    println!(
        "max value rel. error (segmented ForwardValue vs. closed form): {max_value_relative_error:.3e}"
    );
    println!(
        "max gradient rel. error (segmented ForwardValue vs. symbolic oracle): {max_gradient_relative_error_vs_symbolic:.3e}"
    );
    println!(
        "max symbolic-vs-finite-difference rel. error (oracle self-check): {max_symbolic_vs_finite_difference_relative_error:.3e}"
    );
    println!(
        "min |monolithic wrong value - truth| / |truth| across cases (negative control, must be large): {min_monolithic_wrong_value_relative_difference:.3e}"
    );

    let report = Report {
        description: "issue #60 Stage 2 spike: series-change breakpoint via per-segment \
ForwardValue reseed, cross-checked against a symbolic closed-form oracle and finite differences, \
plus a monolithic-wrong-value negative control."
            .to_string(),
        cases,
        max_value_relative_error,
        max_gradient_relative_error_vs_symbolic,
        max_symbolic_vs_finite_difference_relative_error,
        min_monolithic_wrong_value_relative_difference,
    };

    fs::create_dir_all("validation/covariate_series_breakpoint_spike/reports")
        .expect("create reports dir");
    fs::write(
        "validation/covariate_series_breakpoint_spike/reports/covariate_series_breakpoint_spike.json",
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .expect("write report");

    assert!(
        max_value_relative_error < 1e-10,
        "segmented ForwardValue value diverged from the closed-form oracle"
    );
    assert!(
        max_gradient_relative_error_vs_symbolic < 1e-10,
        "segmented ForwardValue gradient diverged from the symbolic oracle"
    );
    assert!(
        max_symbolic_vs_finite_difference_relative_error < 1e-4,
        "symbolic oracle diverged from its own finite-difference cross-check"
    );
    assert!(
        min_monolithic_wrong_value_relative_difference > 1e-3,
        "negative control did not actually differ from the truth on every case"
    );
}
