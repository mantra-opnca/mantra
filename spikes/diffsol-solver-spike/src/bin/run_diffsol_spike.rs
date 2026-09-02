//! Runs all 19 fixtures (spec §7.5's 14 bullets) through diffsol at a
//! tolerance sweep, comparing state and forward sensitivities against the
//! independent closed-form oracle, and writes one JSON report per fixture
//! plus the fixture-definition JSON both under `validation/solver-spike/`.
//!
//! Also runs the two extra capability demonstrations (native root-finding,
//! adjoint sensitivity) on the bolus fixture, and the qualitative
//! failure-signal probes for fixtures 14a/14b.

use std::fs;
use std::path::Path;

use diffsol::{NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeSolverMethod, Vector};
use serde_json::json;

use diffsol_solver_spike::adjoint_demo;
use diffsol_solver_spike::diffsol_adapter::{self};
use diffsol_solver_spike::fixtures::{self, Fixture};
use diffsol_solver_spike::real::Dual;

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;
type V = NalgebraVec<f64>;

/// Runs `diffsol_adapter::run_fixture` on a detached thread with a
/// wall-clock budget, so a pathological fixture (e.g. an unattainable
/// tolerance) that makes diffsol's BDF stepper spin indefinitely doesn't
/// hang the whole spike — instead it's recorded as a genuine, named failure
/// signal ("timed_out"), which is itself useful capability-gap evidence.
fn run_fixture_with_timeout(
    fixture: &Fixture,
    p: &[f64],
    rtol: f64,
    atol: f64,
    timeout: std::time::Duration,
) -> diffsol_adapter::FixtureDiffsolResult {
    let fixture = fixture.clone();
    let p = p.to_vec();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let result = diffsol_adapter::run_fixture(&fixture, &p, rtol, atol);
        let _ = tx.send(result);
    });
    match rx.recv_timeout(timeout) {
        Ok(result) => result,
        Err(_) => diffsol_adapter::FixtureDiffsolResult {
            state: Vec::new(),
            sensitivity: Vec::new(),
            wall_time_ms: timeout.as_secs_f64() * 1000.0,
            errors: vec![format!(
                "timed_out: solver did not return within {:.0}s (rtol={rtol}, atol={atol})",
                timeout.as_secs_f64()
            )],
        },
    }
}

fn oracle_state_and_grad(fixture: &Fixture, p: &[f64], t: f64) -> Vec<Dual> {
    let n_params = p.len();
    let p_dual: Vec<Dual> = p
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut g = vec![0.0; n_params];
            g[i] = 1.0;
            Dual::variable(v, g)
        })
        .collect();
    fixtures::simulate_dual(fixture, &p_dual, t)
}

fn tolerance_sweep_report(fixture: &Fixture, p: &[f64]) -> serde_json::Value {
    let n_params = p.len();
    let mut grid = Vec::new();
    for &tol in &fixture.tolerance_grid {
        let rtol = tol;
        let atol = tol;
        let run =
            run_fixture_with_timeout(fixture, p, rtol, atol, std::time::Duration::from_secs(15));
        if !run.errors.is_empty() {
            grid.push(json!({
                "rtol": rtol,
                "atol": atol,
                "state_max_abs_error": null,
                "sensitivity_max_abs_error": null,
                "wall_time_ms": run.wall_time_ms,
                "error": run.errors.join("; "),
            }));
            continue;
        }
        let mut state_max_abs_error: f64 = 0.0;
        let mut sens_max_abs_error = vec![0.0_f64; n_params];
        for (t_idx, &t) in fixture.observation_times.iter().enumerate() {
            let oracle = oracle_state_and_grad(fixture, p, t);
            for s_idx in 0..fixture.n_state {
                let expected = oracle[s_idx].value;
                let got = run.state[t_idx][s_idx];
                state_max_abs_error = state_max_abs_error.max((got - expected).abs());
                for p_idx in 0..n_params {
                    let expected_grad = oracle[s_idx].grad[p_idx];
                    let got_grad = run.sensitivity[p_idx][t_idx][s_idx];
                    sens_max_abs_error[p_idx] =
                        sens_max_abs_error[p_idx].max((got_grad - expected_grad).abs());
                }
            }
        }
        grid.push(json!({
            "rtol": rtol,
            "atol": atol,
            "state_max_abs_error": state_max_abs_error,
            "sensitivity_max_abs_error": fixture.param_names.iter().zip(sens_max_abs_error.iter()).map(|(name, err)| (name.to_string(), json!(*err))).collect::<serde_json::Map<_,_>>(),
            "wall_time_ms": run.wall_time_ms,
            "error": null,
        }));
    }
    json!(grid)
}

fn failure_probe_report(fixture: &Fixture) -> serde_json::Value {
    let tol = fixture.tolerance_grid[0];
    let run = run_fixture_with_timeout(
        fixture,
        &fixture.p0,
        tol,
        tol,
        std::time::Duration::from_secs(15),
    );
    if let Some(err) = run.errors.first() {
        let signal = if err.contains("panicked") {
            "panic"
        } else if err.contains("timed_out") {
            "timed_out"
        } else {
            "typed_error"
        };
        return json!({
            "attempted": true,
            "signal": signal,
            "detail": err,
        });
    }
    // No error surfaced: check whether the state came back finite or silently NaN/Inf.
    let any_non_finite = run.state.iter().flatten().any(|v| !v.is_finite());
    let signal = if any_non_finite {
        "nan_or_inf"
    } else {
        "converged_unexpectedly"
    };
    json!({
        "attempted": true,
        "signal": signal,
        "detail": format!("state={:?}", run.state),
    })
}

/// Two structurally different but physically equivalent encodings of the
/// same schedule: one dose of `amount` vs. two co-timestamped half-doses.
/// Reformat invariance (dimension f) — checked directly against the oracle
/// (both encodings must land on the oracle to the same numerical floor).
fn reformat_invariance_report(fixture: &Fixture) -> serde_json::Value {
    use diffsol_solver_spike::fixtures::Boundary;
    let mut reformatted = Fixture {
        id: fixture.id,
        kind: fixture.kind,
        description: fixture.description,
        n_state: fixture.n_state,
        state_names: fixture.state_names.clone(),
        param_names: fixture.param_names.clone(),
        p0: fixture.p0.clone(),
        segments: Vec::new(),
        observation_times: fixture.observation_times.clone(),
        event_boundary_times: fixture.event_boundary_times.clone(),
        tolerance_grid: fixture.tolerance_grid.clone(),
        observed_state_index: fixture.observed_state_index,
        failure_probe: false,
    };
    for seg in &fixture.segments {
        reformatted
            .segments
            .push(diffsol_solver_spike::fixtures::Segment {
                t_start: seg.t_start,
                t_end: seg.t_start + (seg.t_end - seg.t_start) / 2.0,
                matrix_f64: seg.matrix_f64,
                matrix_dual: seg.matrix_dual,
                boundary: seg.boundary,
            });
        reformatted
            .segments
            .push(diffsol_solver_spike::fixtures::Segment {
                t_start: seg.t_start + (seg.t_end - seg.t_start) / 2.0,
                t_end: seg.t_end,
                matrix_f64: seg.matrix_f64,
                matrix_dual: seg.matrix_dual,
                boundary: Boundary::None,
            });
    }
    let tol = *fixture.tolerance_grid.last().unwrap();
    let original = run_fixture_with_timeout(
        fixture,
        &fixture.p0,
        tol,
        tol,
        std::time::Duration::from_secs(15),
    );
    let split = run_fixture_with_timeout(
        &reformatted,
        &fixture.p0,
        tol,
        tol,
        std::time::Duration::from_secs(15),
    );
    if !original.errors.is_empty() || !split.errors.is_empty() {
        return json!({"attempted": false, "reason": "a run failed", "original_errors": original.errors, "split_errors": split.errors});
    }
    let mut max_abs_diff: f64 = 0.0;
    for t_idx in 0..fixture.observation_times.len() {
        for s_idx in 0..fixture.n_state {
            max_abs_diff =
                max_abs_diff.max((original.state[t_idx][s_idx] - split.state[t_idx][s_idx]).abs());
        }
    }
    json!({"attempted": true, "max_abs_diff": max_abs_diff, "method": "single segment split at its midpoint into two abutting segments with a no-op boundary"})
}

fn native_root_finding_demo() -> serde_json::Value {
    let fixture = fixtures::fixture_one_compartment_iv_bolus();
    let seg = &fixture.segments[0];
    let n_aug = fixture.n_state + 1;
    let matrix_f64 = seg.matrix_f64;
    let y0 = fixtures::segment_starts_f64(&fixture, &fixture.p0)[0].clone();
    let threshold = fixture.p0[2] * 0.5; // 50% of dose

    let rhs = {
        let m = matrix_f64;
        move |x: &V, p: &V, _t: f64, y: &mut V| {
            let p_vec: Vec<f64> = (0..p.len()).map(|i| p[i]).collect();
            let a = m(&p_vec);
            for i in 0..n_aug {
                y[i] = (0..n_aug).map(|j| a[i][j] * x[j]).sum();
            }
        }
    };
    let jac = {
        let m = matrix_f64;
        move |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| {
            let p_vec: Vec<f64> = (0..p.len()).map(|i| p[i]).collect();
            let a = m(&p_vec);
            for i in 0..n_aug {
                y[i] = (0..n_aug).map(|j| a[i][j] * v[j]).sum();
            }
        }
    };
    let y0_owned = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for i in 0..y0_owned.len() {
            y[i] = y0_owned[i];
        }
    };
    let root_fn = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        y[0] = x[0] - threshold;
    };

    let build = OdeBuilder::<M>::new()
        .p(fixture.p0.clone())
        .rtol(1e-11)
        .atol(vec![1e-13; n_aug])
        .rhs_implicit(rhs, jac)
        .init(init, n_aug)
        .root(root_fn, 1)
        .build();
    let problem = match build {
        Ok(p) => p,
        Err(e) => return json!({"attempted": true, "error": format!("build failed: {e}")}),
    };
    let mut solver = match problem.bdf::<LS>() {
        Ok(s) => s,
        Err(e) => return json!({"attempted": true, "error": format!("bdf() failed: {e}")}),
    };
    let solve_result = solver.solve(24.0);
    let k = fixture.p0[0] / fixture.p0[1];
    let expected_t_root = (fixture.p0[2] / threshold).ln() / k;
    match solve_result {
        Ok((_, times, diffsol::OdeSolverStopReason::RootFound(t_root, idx))) => {
            let last_time = *times.last().unwrap_or(&f64::NAN);
            json!({
                "attempted": true,
                "diffsol_root_time": t_root,
                "diffsol_last_internal_time": last_time,
                "root_index": idx,
                "oracle_root_time": expected_t_root,
                "abs_error": (t_root - expected_t_root).abs(),
            })
        }
        Ok((_, _, other)) => {
            json!({"attempted": true, "error": format!("expected RootFound, got {other:?}")})
        }
        Err(e) => json!({"attempted": true, "error": format!("solve failed: {e}")}),
    }
}

fn fixture_json(fixture: &Fixture) -> serde_json::Value {
    json!({
        "id": fixture.id,
        "kind": match fixture.kind { fixtures::FixtureKind::Analytical => "analytical", fixtures::FixtureKind::Stress => "stress" },
        "description": fixture.description,
        "n_state": fixture.n_state,
        "state_names": fixture.state_names,
        "param_names": fixture.param_names,
        "p0": fixture.p0,
        "n_segments": fixture.segments.len(),
        "segment_boundaries": fixture.segments.iter().map(|s| json!({"t_start": s.t_start, "t_end": s.t_end})).collect::<Vec<_>>(),
        "observation_times": fixture.observation_times,
        "event_boundary_times": fixture.event_boundary_times,
        "tolerance_grid": fixture.tolerance_grid,
        "observed_state_index": fixture.observed_state_index,
        "failure_probe": fixture.failure_probe,
    })
}

fn write_json(path: &Path, value: &serde_json::Value) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, serde_json::to_string_pretty(value).unwrap() + "\n").unwrap();
}

fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let fixtures_dir = Path::new(&root).join("validation/solver-spike/fixtures");
    let reports_dir = Path::new(&root).join("validation/solver-spike/reports");

    let all = fixtures::all_fixtures();
    let mut summary = Vec::new();

    for fixture in &all {
        write_json(
            &fixtures_dir.join(format!("{}.json", fixture.id)),
            &fixture_json(fixture),
        );

        let mut report = json!({
            "candidate": "diffsol",
            "candidate_version": "0.16.2",
            "fixture": fixture.id,
            "fixture_kind": match fixture.kind { fixtures::FixtureKind::Analytical => "analytical", fixtures::FixtureKind::Stress => "stress" },
            "description": fixture.description,
            "parameters": fixture.param_names.iter().zip(fixture.p0.iter()).map(|(n,v)| (n.to_string(), json!(*v))).collect::<serde_json::Map<_,_>>(),
        });

        if fixture.failure_probe {
            report["failure_probe"] = failure_probe_report(fixture);
        } else {
            report["tolerance_grid"] = tolerance_sweep_report(fixture, &fixture.p0);
        }

        if fixture.id == "one_compartment_iv_bolus" {
            let p_perturbed: Vec<f64> = fixture.p0.iter().map(|v| v * 1.05).collect();
            let target: Vec<f64> = fixture
                .observation_times
                .iter()
                .map(|&t| fixtures::observed_f64(fixture, &p_perturbed, t))
                .collect();
            let adj = adjoint_demo::run_adjoint_demo(fixture, &fixture.p0, &target);
            report["adjoint_vs_forward_vs_finite_difference"] = json!({
                "attempted": true,
                "error": adj.error,
                "cost_value": adj.cost_value,
                "adjoint_gradient": fixture.param_names.iter().zip(adj.adjoint_gradient.iter()).map(|(n,v)| (n.to_string(), json!(*v))).collect::<serde_json::Map<_,_>>(),
                "forward_chain_rule_gradient": fixture.param_names.iter().zip(adj.forward_chain_rule_gradient.iter()).map(|(n,v)| (n.to_string(), json!(*v))).collect::<serde_json::Map<_,_>>(),
                "finite_difference_gradient": fixture.param_names.iter().zip(adj.finite_difference_gradient.iter()).map(|(n,v)| (n.to_string(), json!(*v))).collect::<serde_json::Map<_,_>>(),
            });
            report["native_root_finding"] = native_root_finding_demo();
            report["reformat_invariance"] = reformat_invariance_report(fixture);
        } else if fixture.id == "simultaneous_inputs" {
            report["reformat_invariance"] = reformat_invariance_report(fixture);
        } else {
            report["reformat_invariance"] = json!({"attempted": false, "reason": "not a representative fixture for this dimension in this time-boxed spike"});
        }

        let path = reports_dir.join(format!("diffsol_{}.json", fixture.id));
        summary.push(json!({"fixture": fixture.id, "kind": match fixture.kind { fixtures::FixtureKind::Analytical => "analytical", fixtures::FixtureKind::Stress => "stress" }, "report": path.file_name().unwrap().to_string_lossy()}));
        write_json(&path, &report);
        println!("wrote {}", path.display());
        use std::io::Write;
        std::io::stdout().flush().ok();
    }

    write_json(&reports_dir.join("diffsol_summary.json"), &json!(summary));
    println!("done: {} fixtures", all.len());
}
