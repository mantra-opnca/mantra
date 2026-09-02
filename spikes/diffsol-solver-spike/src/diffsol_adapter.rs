//! Generic diffsol driver for one [`Segment`] of an [`crate::fixtures::Fixture`].
//!
//! Every fixture's dynamics are expressed only as `Segment::matrix_f64`/
//! `matrix_dual` (see `fixtures.rs`), so this module needs exactly one
//! generic RHS/Jacobian/forward-sensitivity adapter, reused by every one of
//! the 19 fixture entries — no per-fixture diffsol boilerplate.
//!
//! Each segment is solved as its own initial-value problem, starting from
//! the state (and exact parameter-sensitivity of that state) computed by the
//! independent oracle in `fixtures.rs` — never from a prior diffsol run.
//! This isolates "does diffsol's stepper reproduce the closed form given the
//! same starting point" from any cross-segment error accumulation, and is
//! stated explicitly in `validation/solver-spike/README.md`.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use diffsol::{
    DenseMatrix, NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, SensitivitiesOdeSolverMethod,
    Vector,
};

use crate::fixtures;
use crate::fixtures::Segment;
use crate::real::Dual;

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;
type V = NalgebraVec<f64>;

fn to_vec(v: &V) -> Vec<f64> {
    (0..v.len()).map(|i| v[i]).collect()
}

/// A single-direction [`Dual`]'s directional derivative, treating an empty
/// (broadcast) gradient — a structural constant like `T::zero()`/`T::one()`
/// in the augmented matrix — as exactly zero.
fn grad0(d: &Dual) -> f64 {
    d.grad.first().copied().unwrap_or(0.0)
}

pub struct SegmentDiffsolResult {
    /// `state[time_idx][state_idx]`, augmented (`n_state+1` components).
    pub state: Vec<Vec<f64>>,
    /// `sensitivity[param_idx][time_idx][state_idx]`.
    pub sensitivity: Vec<Vec<Vec<f64>>>,
    pub wall_time_ms: f64,
    pub error: Option<String>,
}

/// Solve one segment's augmented linear ODE + forward-sensitivity ODE with
/// diffsol's BDF stepper, from an oracle-supplied `(y0, dy0_dp)`, evaluated
/// at `local_times` (relative to the segment start, in `[0, t_end-t_start]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_segment(
    seg: &Segment,
    p: &[f64],
    y0: &[f64],
    dy0_dp: &[Vec<f64>],
    local_times: &[f64],
    rtol: f64,
    atol: f64,
) -> SegmentDiffsolResult {
    let n_aug = y0.len();
    let matrix_f64 = seg.matrix_f64;
    let matrix_dual = seg.matrix_dual;
    let y0_owned = y0.to_vec();
    let dy0_dp_owned = dy0_dp.to_vec();
    let p_owned = p.to_vec();
    let times_owned = local_times.to_vec();

    let start = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let rhs = move |x: &V, p: &V, _t: f64, y: &mut V| {
            let p_vec = to_vec(p);
            let a = matrix_f64(&p_vec);
            for i in 0..n_aug {
                let mut acc = 0.0;
                for j in 0..n_aug {
                    acc += a[i][j] * x[j];
                }
                y[i] = acc;
            }
        };
        let jac = move |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec = to_vec(p);
            let a = matrix_f64(&p_vec);
            for i in 0..n_aug {
                let mut acc = 0.0;
                for j in 0..n_aug {
                    acc += a[i][j] * v[j];
                }
                y[i] = acc;
            }
        };
        let sens = move |x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec = to_vec(p);
            let v_vec = to_vec(v);
            let p_dual: Vec<Dual> = p_vec
                .iter()
                .zip(v_vec.iter())
                .map(|(&pi, &vi)| Dual::variable(pi, vec![vi]))
                .collect();
            let a_dual = matrix_dual(&p_dual);
            for i in 0..n_aug {
                let mut acc = 0.0;
                for j in 0..n_aug {
                    acc += grad0(&a_dual[i][j]) * x[j];
                }
                y[i] = acc;
            }
        };
        let y0_for_init = y0_owned.clone();
        let init = move |_p: &V, _t: f64, y: &mut V| {
            for i in 0..y0_for_init.len() {
                y[i] = y0_for_init[i];
            }
        };
        let dy0_dp_for_init = dy0_dp_owned.clone();
        let init_sens = move |_p: &V, _t: f64, v: &V, y: &mut V| {
            let v_vec = to_vec(v);
            for i in 0..n_aug {
                let mut acc = 0.0;
                for (k, dy0_dp_k) in dy0_dp_for_init.iter().enumerate() {
                    acc += v_vec[k] * dy0_dp_k[i];
                }
                y[i] = acc;
            }
        };

        let problem = OdeBuilder::<M>::new()
            .p(p_owned.clone())
            .rtol(rtol)
            .atol(vec![atol; n_aug])
            .sens_rtol(rtol)
            .sens_atol(vec![atol; n_aug])
            .rhs_sens_implicit(rhs, jac, sens)
            .init_sens(init, init_sens, n_aug)
            .build()
            .map_err(|e| format!("build failed: {e}"))?;

        let mut solver = problem
            .bdf_sens::<LS>()
            .map_err(|e| format!("bdf_sens construction failed: {e}"))?;

        let (y_mat, sens_mats, _stop) = solver
            .solve_dense_sensitivities(&times_owned)
            .map_err(|e| format!("solve_dense_sensitivities failed: {e}"))?;

        let ntimes = times_owned.len();
        let state: Vec<Vec<f64>> = (0..ntimes)
            .map(|t_idx| (0..n_aug).map(|i| y_mat.get_index(i, t_idx)).collect())
            .collect();
        let sensitivity: Vec<Vec<Vec<f64>>> = sens_mats
            .iter()
            .map(|mat| {
                (0..ntimes)
                    .map(|t_idx| (0..n_aug).map(|i| mat.get_index(i, t_idx)).collect())
                    .collect()
            })
            .collect();
        Ok::<_, String>((state, sensitivity))
    }));

    let wall_time_ms = start.elapsed().as_secs_f64() * 1000.0;
    match result {
        Ok(Ok((state, sensitivity))) => SegmentDiffsolResult {
            state,
            sensitivity,
            wall_time_ms,
            error: None,
        },
        Ok(Err(msg)) => SegmentDiffsolResult {
            state: Vec::new(),
            sensitivity: Vec::new(),
            wall_time_ms,
            error: Some(msg),
        },
        Err(panic_payload) => {
            let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic (non-string payload)".to_string()
            };
            SegmentDiffsolResult {
                state: Vec::new(),
                sensitivity: Vec::new(),
                wall_time_ms,
                error: Some(format!("panicked: {msg}")),
            }
        }
    }
}

pub struct FixtureDiffsolResult {
    /// `state[time_idx][state_idx]`, in the same order as
    /// `fixture.observation_times` (non-augmented, `n_state` components).
    pub state: Vec<Vec<f64>>,
    /// `sensitivity[param_idx][time_idx][state_idx]`.
    pub sensitivity: Vec<Vec<Vec<f64>>>,
    pub wall_time_ms: f64,
    /// Any per-segment diffsol errors (empty if every segment succeeded).
    pub errors: Vec<String>,
}

/// Run every segment of `fixture` through diffsol, each starting from the
/// independent oracle's exact `(y0, dy0/dp)` for that segment (see the
/// module doc), and gather the results back at `fixture.observation_times`.
pub fn run_fixture(
    fixture: &crate::fixtures::Fixture,
    p: &[f64],
    rtol: f64,
    atol: f64,
) -> FixtureDiffsolResult {
    let n = fixture.n_state;
    let n_params = p.len();
    let n_times = fixture.observation_times.len();

    let starts_f64 = fixtures::segment_starts_f64(fixture, p);
    let p_dual: Vec<Dual> = p
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut g = vec![0.0; n_params];
            g[i] = 1.0;
            Dual::variable(v, g)
        })
        .collect();
    let starts_dual = fixtures::segment_starts_dual(fixture, &p_dual);

    // Assign each requested global time to the first segment whose t_end
    // covers it — identical rule to `fixtures::simulate_f64`'s own chaining.
    let mut segment_of_time = vec![0usize; n_times];
    for (t_idx, &t) in fixture.observation_times.iter().enumerate() {
        let mut assigned = fixture.segments.len().saturating_sub(1);
        for (seg_idx, seg) in fixture.segments.iter().enumerate() {
            if t <= seg.t_end {
                assigned = seg_idx;
                break;
            }
        }
        segment_of_time[t_idx] = assigned;
    }

    let mut state = vec![vec![0.0; n]; n_times];
    let mut sensitivity = vec![vec![vec![0.0; n]; n_times]; n_params];
    let mut errors = Vec::new();
    let mut wall_time_ms = 0.0;

    for (seg_idx, seg) in fixture.segments.iter().enumerate() {
        let mut local_time_indices: Vec<usize> = (0..n_times)
            .filter(|&t_idx| segment_of_time[t_idx] == seg_idx)
            .collect();
        if local_time_indices.is_empty() {
            continue;
        }
        // diffsol's `solve_dense_sensitivities` requires `t_eval` increasing;
        // `fixture.observation_times` need not be globally sorted, so sort
        // each segment's slice by local time before calling it, scattering
        // results back to their original global `t_idx` below.
        local_time_indices.sort_by(|&a, &b| {
            fixture.observation_times[a]
                .partial_cmp(&fixture.observation_times[b])
                .unwrap()
        });
        let local_times: Vec<f64> = local_time_indices
            .iter()
            .map(|&t_idx| (fixture.observation_times[t_idx] - seg.t_start).max(0.0))
            .collect();
        let y0 = &starts_f64[seg_idx];
        let dy0_dp: Vec<Vec<f64>> = (0..n_params)
            .map(|k| {
                starts_dual[seg_idx]
                    .iter()
                    .map(|d| d.grad.get(k).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect();

        let result = solve_segment(seg, p, y0, &dy0_dp, &local_times, rtol, atol);
        wall_time_ms += result.wall_time_ms;
        if let Some(err) = result.error {
            errors.push(format!("segment {seg_idx}: {err}"));
            continue;
        }
        for (local_idx, &t_idx) in local_time_indices.iter().enumerate() {
            state[t_idx] = result.state[local_idx][..n].to_vec();
            for p_idx in 0..n_params {
                sensitivity[p_idx][t_idx] = result.sensitivity[p_idx][local_idx][..n].to_vec();
            }
        }
    }

    FixtureDiffsolResult {
        state,
        sensitivity,
        wall_time_ms,
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::real::Dual;

    #[test]
    fn bolus_state_and_sensitivity_match_oracle() {
        let fx = fixtures::fixture_one_compartment_iv_bolus();
        let seg = &fx.segments[0];
        let n_params = fx.p0.len();
        let y0 = vec![fx.p0[2], 1.0]; // [central, constant channel], augmented Set boundary
        let dy0_dp = vec![
            vec![0.0, 0.0], // dCL
            vec![0.0, 0.0], // dV
            vec![1.0, 0.0], // dDose: dCentral/dDose = 1
        ];
        let local_times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let rtol = 1e-9;
        let atol = 1e-12;
        let result = solve_segment(seg, &fx.p0, &y0, &dy0_dp, &local_times, rtol, atol);
        assert!(result.error.is_none(), "diffsol error: {:?}", result.error);

        for (t_idx, &t) in local_times.iter().enumerate() {
            let expected = fixtures::observed_f64(&fx, &fx.p0, t);
            let got = result.state[t_idx][0];
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-6, "t={t}: diffsol={got} oracle={expected}");
        }

        let p_dual: Vec<Dual> = fx
            .p0
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let mut g = vec![0.0; n_params];
                g[i] = 1.0;
                Dual::variable(v, g)
            })
            .collect();
        for (t_idx, &t) in local_times.iter().enumerate() {
            let expected = fixtures::observed_dual(&fx, &p_dual, t);
            for (p_idx, expected_grad) in expected.grad.iter().enumerate() {
                let got = result.sensitivity[p_idx][t_idx][0];
                let scale = expected_grad.abs().max(1.0);
                assert!(
                    (got - expected_grad).abs() / scale < 1e-5,
                    "t={t} param={p_idx}: diffsol={got} oracle={expected_grad}"
                );
            }
        }
    }

    #[test]
    fn run_fixture_matches_oracle_state_and_sensitivity_across_analytical_fixtures() {
        let fixture_builders: Vec<(&str, fn() -> fixtures::Fixture)> = vec![
            ("bolus", fixtures::fixture_one_compartment_iv_bolus),
            ("infusion", fixtures::fixture_one_compartment_infusion),
            ("oral", fixtures::fixture_one_compartment_oral),
            (
                "oral_singular",
                fixtures::fixture_one_compartment_oral_singular,
            ),
            (
                "repeated_dosing",
                fixtures::fixture_repeated_dosing_steady_state,
            ),
            ("two_cpt_iv", fixtures::fixture_two_compartment_iv_bolus),
            ("two_cpt_oral", fixtures::fixture_two_compartment_oral),
            (
                "mass_conservation",
                fixtures::fixture_two_compartment_mass_conservation,
            ),
            ("state_reset", fixtures::fixture_state_reset),
            ("simultaneous_inputs", fixtures::fixture_simultaneous_inputs),
            ("stiff_turnover", fixtures::fixture_stiff_linear_turnover),
            (
                "time_varying_covariate",
                fixtures::fixture_time_varying_covariate_discontinuity,
            ),
            (
                "observation_adjacent",
                fixtures::fixture_observation_adjacent_to_dose,
            ),
        ];

        for (name, build) in fixture_builders {
            let fx = build();
            let n_params = fx.p0.len();
            let rtol = 1e-8;
            let atol = 1e-10;
            let result = run_fixture(&fx, &fx.p0, rtol, atol);
            assert!(
                result.errors.is_empty(),
                "{name}: diffsol errors: {:?}",
                result.errors
            );

            let p_dual: Vec<Dual> = fx
                .p0
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let mut g = vec![0.0; n_params];
                    g[i] = 1.0;
                    Dual::variable(v, g)
                })
                .collect();

            for (t_idx, &t) in fx.observation_times.iter().enumerate() {
                let expected_state = fixtures::simulate_dual(&fx, &p_dual, t);
                for s_idx in 0..fx.n_state {
                    let expected = expected_state[s_idx].value;
                    let got = result.state[t_idx][s_idx];
                    let scale = expected.abs().max(1.0);
                    assert!(
                        (got - expected).abs() / scale < 1e-5,
                        "{name} t={t} state={s_idx}: diffsol={got} oracle={expected} (scale={scale})"
                    );
                    for p_idx in 0..n_params {
                        let expected_grad = expected_state[s_idx].grad[p_idx];
                        let got_grad = result.sensitivity[p_idx][t_idx][s_idx];
                        let grad_scale = expected_grad.abs().max(1.0);
                        assert!(
                            (got_grad - expected_grad).abs() / grad_scale < 1e-3,
                            "{name} t={t} state={s_idx} param={p_idx}: diffsol={got_grad} oracle={expected_grad}"
                        );
                    }
                }
            }
        }
    }
}
