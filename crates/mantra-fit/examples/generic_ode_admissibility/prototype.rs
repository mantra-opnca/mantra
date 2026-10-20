//! Phase 1 of issue #14: the positivity-preserving prototypes on a fixture's events, and the check
//! that a fixture's declared production-destruction twin is its model's right-hand side.
//!
//! Outside production dispatch and the grammar by construction: these schemes read the hand
//! declaration in `pds.rs`, never a compiled model, and nothing in `mantra-engine` can reach them.
//!
//! `prototype` request: `{fixture, params, initial, doses: [{time, amount, compartment,
//! duration?}], outputs: [time], runs: [{scheme, rtol, atol?, lambda?}], repeats}`, with model
//! compartment indices. A bolus lands at its time before an output at the same time is read; an
//! infusion is a constant production over `[time, time + duration)`. Every dose, infusion boundary
//! and output time is stepped onto exactly: there is no interpolant, so an output is a step's end
//! state and costs whatever landing on it costs.

use mantra_types::math;
use std::time::Instant;

use mantra_model::{DualNumber, ForwardValue};
use serde_json::{json, Value};

use crate::mprk::{self, Work};
use crate::nsfd;
use crate::pds::Pds;

#[derive(Clone, Copy, Debug)]
enum Scheme {
    Mpe,
    Mprk22,
    MpDeC(usize),
    Nsfd(f64),
}

impl Scheme {
    fn parse(run: &Value) -> Scheme {
        match run["scheme"].as_str().expect("scheme") {
            "mpe" => Scheme::Mpe,
            "mprk22" => Scheme::Mprk22,
            "mpdec3" => Scheme::MpDeC(3),
            "mpdec4" => Scheme::MpDeC(4),
            "nsfd" => Scheme::Nsfd(run["lambda"].as_f64().expect("nsfd needs lambda")),
            other => panic!("unknown scheme {other}"),
        }
    }

    /// The order of the step's error estimate, which sets the controller's exponent.
    fn estimate_order(self) -> f64 {
        match self {
            Scheme::Mpe | Scheme::Nsfd(_) | Scheme::Mprk22 => 2.0,
            Scheme::MpDeC(k) => k as f64,
        }
    }
}

struct Run<'a> {
    pds: &'a Pds,
    scheme: Scheme,
    theta: Vec<Vec<f64>>,
    rtol: f64,
    atol: f64,
    /// A fixed step (the order study): every attempt is taken, none is estimated.
    fixed_dt: Option<f64>,
    work: Work,
    accepted: u64,
    rejected: u64,
    /// The smallest amount of any state a step produced, accepted or rejected, high or low.
    min_any: Vec<f64>,
    /// The smallest accepted amount, in model compartments.
    min_accepted: Vec<f64>,
    max_lift_gap: f64,
}

const STEP_BUDGET: u64 = 200_000;

impl Run<'_> {
    /// One attempt: `(solution, embedded or doubled comparison)`.
    fn attempt(&mut self, y: &[f64], q: &[f64], dt: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        match self.scheme {
            Scheme::Mpe => {
                let half = mprk::mpe(self.pds, y, q, 0.5 * dt, &mut self.work)?;
                let two = mprk::mpe(self.pds, &half, q, 0.5 * dt, &mut self.work)?;
                let full = mprk::mpe(self.pds, y, q, dt, &mut self.work)?;
                Some((two, full))
            }
            Scheme::Mprk22 => mprk::mprk22(self.pds, y, q, dt, &mut self.work),
            Scheme::MpDeC(k) => mprk::mpdec(self.pds, y, q, dt, k, &self.theta, &mut self.work),
            Scheme::Nsfd(lambda) => Some(nsfd::doubled(self.pds, y, q, dt, lambda, &mut self.work)),
        }
    }

    fn fold_min(into: &mut [f64], values: &[f64]) {
        for (low, &v) in into.iter_mut().zip(values) {
            if v < *low {
                *low = v;
            }
        }
    }

    /// Integrates `y` from `t` to `t_end` with productions `q`, landing on `t_end`.
    fn advance(
        &mut self,
        y: &mut Vec<f64>,
        t: f64,
        t_end: f64,
        q: &[f64],
        dt_guess: &mut f64,
    ) -> Result<(), String> {
        let mut t = t;
        let min_dt = 1e-14 * t_end.abs().max(1.0);
        while t < t_end {
            if self.accepted + self.rejected > STEP_BUDGET {
                return Err("step budget exceeded".into());
            }
            let remaining = t_end - t;
            if let Some(h) = self.fixed_dt {
                let dt = h.min(remaining);
                let Some((high, low)) = self.attempt(y, q, dt) else {
                    return Err(format!("singular stage system at t={t}"));
                };
                // A fixed step takes every attempt; one that is not finite (the NSFD denominator
                // `exp(lambda h)` overflows on a long step) ends the run.
                if !high.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "non-finite state at t={t} with a fixed step of {dt}"
                    ));
                }
                Self::fold_min(&mut self.min_any, &high);
                Self::fold_min(&mut self.min_any, &low);
                self.accepted += 1;
                *y = high;
                Self::fold_min(&mut self.min_accepted, &self.pds.project(y));
                self.max_lift_gap = self.max_lift_gap.max(self.pds.lift_gap(y));
                t = if dt == remaining { t_end } else { t + dt };
                continue;
            }
            let mut dt = dt_guess.min(remaining);
            if dt < min_dt {
                return Err(format!("step size underflowed at t={t}"));
            }
            let Some((high, low)) = self.attempt(y, q, dt) else {
                return Err(format!("singular stage system at t={t}"));
            };
            Self::fold_min(&mut self.min_any, &high);
            Self::fold_min(&mut self.min_any, &low);
            let n = y.len();
            // A non-finite attempt has a non-finite error estimate and is refused below.
            let finite = high.iter().chain(&low).all(|v| v.is_finite());
            let err = ((0..n)
                .map(|i| {
                    let scale = self.atol + self.rtol * y[i].abs().max(high[i].abs());
                    ((high[i] - low[i]) / scale).powi(2)
                })
                .sum::<f64>()
                / n as f64)
                .sqrt();
            let exponent = 1.0 / self.scheme.estimate_order();
            if finite && err.is_finite() && err <= 1.0 {
                self.accepted += 1;
                *y = high;
                Self::fold_min(&mut self.min_accepted, &self.pds.project(y));
                self.max_lift_gap = self.max_lift_gap.max(self.pds.lift_gap(y));
                t = if dt == remaining { t_end } else { t + dt };
                let grow = if err == 0.0 {
                    5.0
                } else {
                    (0.9 * math::powf(err, -exponent)).clamp(0.2, 5.0)
                };
                // A step cut short to land on `t_end` leaves the guess where it was.
                if dt == *dt_guess {
                    *dt_guess = dt * grow;
                }
            } else {
                self.rejected += 1;
                let shrink = if err.is_finite() {
                    (0.9 * math::powf(err, -exponent)).clamp(0.1, 0.9)
                } else {
                    0.1
                };
                dt *= shrink;
                *dt_guess = dt;
            }
        }
        Ok(())
    }
}

/// Every time the integration must land on, ascending: doses, infusion ends and outputs.
fn stop_times(doses: &[Value], outputs: &[f64]) -> Vec<f64> {
    let mut times: Vec<f64> = outputs.to_vec();
    for dose in doses {
        let time = dose["time"].as_f64().expect("dose time");
        times.push(time);
        if let Some(duration) = dose["duration"].as_f64() {
            times.push(time + duration);
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    times
}

type Written = Vec<(f64, Vec<f64>)>;

fn integrate<'a>(
    pds: &'a Pds,
    scheme: Scheme,
    request: &Value,
    run: &Value,
) -> (Result<Written, String>, Run<'a>) {
    let rtol = run["rtol"].as_f64().unwrap_or(1.0);
    let mut state = Run {
        pds,
        scheme,
        theta: match scheme {
            Scheme::MpDeC(k) => mprk::mpdec_weights(k - 1),
            _ => Vec::new(),
        },
        rtol,
        atol: run["atol"].as_f64().unwrap_or(rtol * 1e-2),
        fixed_dt: run["fixed_dt"].as_f64(),
        work: Work::default(),
        accepted: 0,
        rejected: 0,
        min_any: vec![f64::INFINITY; pds.len()],
        min_accepted: vec![f64::INFINITY; pds.model_len()],
        max_lift_gap: 0.0,
    };
    let initial: Vec<f64> = serde_json::from_value(request["initial"].clone()).expect("initial");
    let doses = request["doses"].as_array().expect("doses").clone();
    let outputs: Vec<f64> = serde_json::from_value(request["outputs"].clone()).expect("outputs");
    let mut y = pds.lift(&initial);
    let mut t = request["t0"].as_f64().unwrap_or(0.0);
    let mut dt_guess = f64::INFINITY;
    let mut written = Vec::with_capacity(outputs.len());
    let base_sources = pds.sources();
    let result = (|| {
        for stop in stop_times(&doses, &outputs) {
            // Productions in force over (t, stop): synthesis plus every running infusion.
            let mut q = base_sources.clone();
            for dose in &doses {
                if let Some(duration) = dose["duration"].as_f64() {
                    let start = dose["time"].as_f64().unwrap();
                    if start <= t && t < start + duration {
                        let index = pds.twin_index(dose["compartment"].as_u64().unwrap() as usize);
                        q[index] += dose["amount"].as_f64().unwrap() / duration;
                    }
                }
            }
            if stop > t {
                if !dt_guess.is_finite() {
                    dt_guess = stop - t;
                }
                state.advance(&mut y, t, stop, &q, &mut dt_guess)?;
                t = stop;
            }
            for dose in &doses {
                if dose["time"].as_f64() == Some(t) && dose["duration"].is_null() {
                    let index = pds.twin_index(dose["compartment"].as_u64().unwrap() as usize);
                    y[index] += dose["amount"].as_f64().unwrap();
                }
            }
            if outputs.contains(&t) {
                written.push((t, y.clone()));
            }
        }
        Ok(written)
    })();
    (result, state)
}

pub fn run(request: &Value) -> Value {
    let pds = Pds::from_request(
        request["fixture"].as_str().expect("fixture"),
        &request["params"],
    );
    let repeats = request["repeats"].as_u64().unwrap_or(3) as usize;
    let mut results = Vec::new();
    for run in request["runs"].as_array().expect("runs") {
        let scheme = Scheme::parse(run);
        let (outcome, state) = integrate(&pds, scheme, request, run);
        let mut times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let started = Instant::now();
            let _ = integrate(&pds, scheme, request, run);
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let finite = |v: &[f64]| -> Value {
            Value::Array(
                v.iter()
                    .map(|&x| if x.is_finite() { json!(x) } else { Value::Null })
                    .collect(),
            )
        };
        let mut result = json!({
            "run": run,
            "ok": outcome.is_ok(),
            "wall_ms": times[times.len() / 2],
            "accepted_steps": state.accepted,
            "rejected_steps": state.rejected,
            "flow_evaluations": state.work.flow_evaluations,
            "linear_solves": state.work.linear_solves,
            "folded_terms": state.work.folded_terms,
            "min_any_stage": finite(&state.min_any),
            "accepted_min": finite(&state.min_accepted),
            "max_lift_gap": state.max_lift_gap,
        });
        match outcome {
            Ok(written) => {
                result["outputs"] = Value::Array(
                    written
                        .iter()
                        .map(|(t, y)| {
                            json!({
                                "time": t,
                                "amounts": pds.project(y),
                                "twin": y,
                            })
                        })
                        .collect(),
                );
            }
            Err(message) => result["error"] = json!(message),
        }
        results.push(result);
    }
    json!({ "mode": "prototype", "results": results })
}

/// The declared twin against the compiled model's own right-hand side at random admissible states
/// (a fixed-seed linear congruential generator: the check needs spread, not statistics).
pub fn twin(request: &Value) -> Value {
    let plan = crate::load_plan(request["model"].as_str().expect("model"));
    let pds = Pds::from_request(
        request["fixture"].as_str().expect("fixture"),
        &request["params"],
    );
    let scales: Vec<f64> = serde_json::from_value(request["scales"].clone()).expect("scales");
    let samples = request["samples"].as_u64().unwrap_or(200) as usize;
    let eta = vec![0.0; plan.eta_dimension()];
    let (fixed, random) = plan.seed_fixed_and_random(&eta);
    let compartments = match &plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => ode.compartments.clone(),
        _ => panic!("the twin check needs a generic_ode model"),
    };
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut uniform = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut worst_absolute: f64 = 0.0;
    let mut worst_relative: f64 = 0.0;
    let mut worst_lifted_pair: f64 = 0.0;
    let mut scratch: Vec<ForwardValue> = Vec::new();
    for _ in 0..samples {
        // Amounts spread over decades below each scale, so near-empty states are sampled too.
        let state: Vec<f64> = scales
            .iter()
            .map(|&scale| scale * math::powf(10f64, -6.0 * uniform()))
            .collect();
        let width = fixed.values().next().map_or(0, |f| f.derivatives.len());
        let state_map = compartments
            .iter()
            .zip(&state)
            .map(|(id, &v)| (id.clone(), ForwardValue::constant(v, width)))
            .collect();
        plan.ode_tape_forward(&fixed, &random, &state_map, &mut scratch)
            .expect("the model's right-hand side at an admissible state");
        let twin_rhs = pds.rhs(&pds.lift(&state), &vec![0.0; pds.len()]);
        for (m, _) in compartments.iter().enumerate() {
            let model = plan.ode_tape_compartment(&scratch, m).unwrap().value;
            let twin = twin_rhs[pds.twin_index(m)];
            let difference = (model - twin).abs();
            worst_absolute = worst_absolute.max(difference);
            worst_relative = worst_relative.max(difference / model.abs().max(1e-300));
        }
        if let Pds::Tmdd { .. } = pds {
            worst_lifted_pair = worst_lifted_pair
                .max((twin_rhs[2] - twin_rhs[3]).abs())
                .max((twin_rhs[6] - twin_rhs[7]).abs());
        }
    }
    json!({
        "mode": "twin",
        "samples": samples,
        "max_absolute_difference": worst_absolute,
        "max_relative_difference": worst_relative,
        "max_lifted_pair_difference": worst_lifted_pair,
    })
}
