//! Issue #256, gate D stage 4a: the first-order solve's Jacobian-vector products, k width-1 tape passes against one dense Jacobian.
//!
//! Usage: first_order_jac_bench MODEL_TEMPLATE.json [--repeats 5] [--evaluations 20000] [--output report.json]
//!
//! diffsol's `SensRhs::call_inplace` evaluates `J s_i + S_i` through the `jac` closure at the state `y`, with an arbitrary
//! `s_i`, `d` times per residual evaluation (about 6.6 JVPs per distinct state on the benchmark fits, 0.5% of them unit
//! vectors; `jacstat` telemetry in README 5.11). Today each is a width-1 `ForwardValue` tape pass seeded with `s_i` on the state
//! leaves. The alternative is one tape pass whose state leaves carry the unit tangents `e_i` (the Jacobian columns), after which
//! any `J s` is a dense `n x n` matrix-vector product. This example times, per distinct state and `d` JVPs,
//!
//! * `tape`: `d` width-1 passes (what the `jac` closure does now),
//! * `dense`: one width-`n` pass, then `d` dense matvecs,
//! * `fused`: one width-`(n+d)` pass (Jacobian columns and the `d` parameter-sensitivity columns together), then `d` matvecs,
//!   against `sens`, the width-`d` pass the stage 3 cache already makes, so `fused - sens` is the extra the Jacobian costs.
//!
//! It first checks that the unit-vector columns equal the width-1 passes bitwise and reports the largest relative difference
//! between the dense and tape JVPs over random directions (they round differently, so it is not zero). On-demand only
//! (`just first-order-jac-bench`).

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use mantra_model::{load_model_package, DualNumber, ForwardValue, SemanticId};

fn time<F: FnMut()>(repeats: usize, evaluations: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..repeats {
        let start = Instant::now();
        for _ in 0..evaluations {
            f();
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / evaluations as f64);
    }
    best
}

/// A seed map's entries with `lead` zero tangents in front: the parameter seeds in slots `lead..lead + d`.
fn shifted(
    map: &BTreeMap<SemanticId, ForwardValue>,
    lead: usize,
    keep: bool,
) -> BTreeMap<SemanticId, ForwardValue> {
    map.iter()
        .map(|(id, v)| {
            let mut derivatives = vec![0.0; lead];
            if keep {
                derivatives.extend_from_slice(&v.derivatives);
            }
            (
                id.clone(),
                ForwardValue {
                    value: v.value,
                    derivatives,
                },
            )
        })
        .collect()
}

fn zero_seeds(map: &BTreeMap<SemanticId, ForwardValue>) -> BTreeMap<SemanticId, ForwardValue> {
    shifted(map, 1, false)
}

fn read(
    plan: &mantra_model::ExecutableModelPlan,
    scratch: &[ForwardValue],
    n: usize,
    k: usize,
) -> Vec<f64> {
    (0..n)
        .map(|c| plan.ode_tape_compartment(scratch, c).unwrap().derivatives[k])
        .collect()
}

/// `y = J v`, summed in column order; `jac[k * n + i]` is `J[i][k]`.
fn matvec(jac: &[f64], n: usize, v: &[f64], y: &mut [f64]) {
    for (i, slot) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (k, vk) in v.iter().enumerate() {
            sum += jac[k * n + i] * vk;
        }
        *slot = sum;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("MODEL_TEMPLATE.json");
    let flag = |name: &str, default: usize| {
        args.iter()
            .position(|a| a == name)
            .map_or(default, |i| args[i + 1].parse().unwrap())
    };
    let (repeats, evaluations) = (flag("--repeats", 5), flag("--evaluations", 20_000));
    let output = args
        .iter()
        .position(|a| a == "--output")
        .map(|i| args[i + 1].clone());
    let plan = load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let eta = vec![0.0; plan.eta_ids.len()];
    let (fixed_full, random_full) = plan.seed_fixed_and_random(&eta);
    let d = fixed_full
        .values()
        .next()
        .map_or(0, |v| v.derivatives.len());
    let names = plan.kernel.compartment_names();
    let n = names.len();
    let x: Vec<f64> = (0..n).map(|i| 0.9 + 0.17 * i as f64).collect();
    // `d` deterministic pseudo-random directions, as arbitrary as the solver's `s_i`.
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let directions: Vec<Vec<f64>> = (0..d).map(|_| (0..n).map(|_| next()).collect()).collect();

    // Leaf maps. Width 1 (`tape`, parameters constant); width n (`dense`); width n + d (`fused`); width d (`sens`).
    let const1 = |map: &BTreeMap<SemanticId, ForwardValue>| zero_seeds(map);
    let (fixed1, random1) = (const1(&fixed_full), const1(&random_full));
    let widen = |map: &BTreeMap<SemanticId, ForwardValue>, width: usize| {
        map.iter()
            .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value, width)))
            .collect::<BTreeMap<_, _>>()
    };
    let (fixed_n, random_n) = (widen(&fixed_full, n), widen(&random_full, n));
    let (fixed_fused, random_fused) = (
        shifted(&fixed_full, n, true),
        shifted(&random_full, n, true),
    );
    let state_with = |width: usize, tangent: &dyn Fn(usize, usize) -> f64| {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let mut leaf = ForwardValue::constant(x[i], width);
                for (k, slot) in leaf.derivatives.iter_mut().enumerate() {
                    *slot = tangent(i, k);
                }
                (SemanticId(name.clone()), leaf)
            })
            .collect::<BTreeMap<_, _>>()
    };
    let unit = |i: usize, k: usize| if i == k { 1.0 } else { 0.0 };
    let state_n = state_with(n, &unit);
    let state_fused = state_with(n + d, &unit);
    let state_d = state_with(d, &|_, _| 0.0);
    let mut state_1: Vec<BTreeMap<SemanticId, ForwardValue>> = directions
        .iter()
        .map(|s| state_with(1, &|i, _| s[i]))
        .collect();
    let mut scratch: Vec<ForwardValue> = Vec::new();

    // Checks. Jacobian from the width-n pass; unit-vector columns must equal width-1 passes bitwise.
    plan.ode_tape_forward(&fixed_n, &random_n, &state_n, &mut scratch)
        .unwrap();
    let jac_cols: Vec<Vec<f64>> = (0..n).map(|k| read(&plan, &scratch, n, k)).collect();
    let jac: Vec<f64> = jac_cols.iter().flatten().copied().collect();
    for (k, column) in jac_cols.iter().enumerate() {
        let e_k = state_with(1, &|i, _| unit(i, k));
        plan.ode_tape_forward(&fixed1, &random1, &e_k, &mut scratch)
            .unwrap();
        let tape: Vec<u64> = read(&plan, &scratch, n, 0)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let dense: Vec<u64> = column.iter().map(|v| v.to_bits()).collect();
        assert_eq!(tape, dense, "unit column {k}: width-1 and width-n differ");
    }
    // The fused pass must reproduce the width-n Jacobian and the width-d sensitivity columns bitwise.
    plan.ode_tape_forward(&fixed_fused, &random_fused, &state_fused, &mut scratch)
        .unwrap();
    let fused_cols: Vec<Vec<u64>> = (0..n + d)
        .map(|k| {
            read(&plan, &scratch, n, k)
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect();
    plan.ode_tape_forward(&fixed_full, &random_full, &state_d, &mut scratch)
        .unwrap();
    for k in 0..d {
        let sens: Vec<u64> = read(&plan, &scratch, n, k)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            fused_cols[n + k],
            sens,
            "sens column {k}: fused and width-d differ"
        );
    }
    for k in 0..n {
        let dense: Vec<u64> = jac_cols[k].iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            fused_cols[k], dense,
            "jac column {k}: fused and width-n differ"
        );
    }
    let mut max_rel = 0.0f64;
    let mut y = vec![0.0; n];
    for (s, state) in directions.iter().zip(&state_1) {
        plan.ode_tape_forward(&fixed1, &random1, state, &mut scratch)
            .unwrap();
        let tape = read(&plan, &scratch, n, 0);
        matvec(&jac, n, s, &mut y);
        let scale = tape.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
        for (a, b) in tape.iter().zip(&y) {
            max_rel = max_rel.max((a - b).abs() / scale);
        }
    }

    let mut sink = vec![0.0f64; n];
    let tape_ns = time(repeats, evaluations, || {
        for state in state_1.iter_mut() {
            plan.ode_tape_forward(
                black_box(&fixed1),
                black_box(&random1),
                black_box(&*state),
                &mut scratch,
            )
            .unwrap();
            sink = read(&plan, &scratch, n, 0);
        }
        black_box(&sink);
    });
    let mut jac_buf = vec![0.0f64; n * n];
    let dense_ns = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&fixed_n),
            black_box(&random_n),
            black_box(&state_n),
            &mut scratch,
        )
        .unwrap();
        for k in 0..n {
            for c in 0..n {
                jac_buf[k * n + c] = plan.ode_tape_compartment(&scratch, c).unwrap().derivatives[k];
            }
        }
        for s in &directions {
            matvec(black_box(&jac_buf), n, black_box(s), &mut y);
            black_box(&y);
        }
    });
    let mut sens_buf = vec![0.0f64; n * d];
    let sens_ns = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&fixed_full),
            black_box(&random_full),
            black_box(&state_d),
            &mut scratch,
        )
        .unwrap();
        for k in 0..d {
            for c in 0..n {
                sens_buf[k * n + c] =
                    plan.ode_tape_compartment(&scratch, c).unwrap().derivatives[k];
            }
        }
        black_box(&sens_buf);
    });
    let fused_ns = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&fixed_fused),
            black_box(&random_fused),
            black_box(&state_fused),
            &mut scratch,
        )
        .unwrap();
        for k in 0..n {
            for c in 0..n {
                jac_buf[k * n + c] = plan.ode_tape_compartment(&scratch, c).unwrap().derivatives[k];
            }
        }
        for k in 0..d {
            for c in 0..n {
                sens_buf[k * n + c] =
                    plan.ode_tape_compartment(&scratch, c).unwrap().derivatives[n + k];
            }
        }
        for s in &directions {
            matvec(black_box(&jac_buf), n, black_box(s), &mut y);
            black_box(&y);
        }
        black_box(&sens_buf);
    });
    // Per distinct state today: the sens pass plus d width-1 JVP passes. Fused: one wider pass plus d matvecs.
    let today = sens_ns + tape_ns;
    println!(
        "{path}: n = {n}, d = {d}: {d} width-1 JVP passes {tape_ns:.0} ns | width-n pass + {d} matvecs {dense_ns:.0} ns | \
         width-d sens pass {sens_ns:.0} ns | fused width-(n+d) pass + {d} matvecs {fused_ns:.0} ns | per state today {today:.0} ns -> \
         fused {fused_ns:.0} ns ({:.2}x) | max rel diff dense vs tape {max_rel:.2e}",
        today / fused_ns
    );
    if let Some(out) = output {
        let report = serde_json::json!({
            "issue": 256, "stage": "gate D, stage 4a", "model": path, "compartments": n, "directions": d,
            "repeats": repeats, "evaluations_per_repeat": evaluations,
            "tape_jvp_ns_per_state": tape_ns, "dense_pass_plus_matvecs_ns": dense_ns,
            "sens_pass_ns": sens_ns, "fused_pass_plus_matvecs_ns": fused_ns,
            "today_ns_per_state": today, "today_over_fused": today / fused_ns,
            "max_relative_difference_dense_vs_tape": max_rel,
            "unit_columns_bitwise_identical": true, "fused_columns_bitwise_identical": true,
        });
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
}
