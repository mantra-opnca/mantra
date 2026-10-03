//! Issue #256, gate D stage 3a: the first-order native-sensitivity closure's tape work, d width-1 passes against one width-d pass.
//!
//! Usage: first_order_sens_tape_bench MODEL_TEMPLATE.json [--repeats 5] [--evaluations 20000]
//!
//! diffsol fills the sensitivity matrix by calling the `sens` closure once per coordinate with `v = e_j`, all at the same
//! `(x, t)`, and each call is one width-1 `ForwardValue` tape pass (`ode.rs`, `solve_ode_segment` / `solve_ode_run`). A first-order
//! dual's gradient entries are independent, so one width-d pass over the joint-coordinate seeds
//! (`ExecutableModelPlan::seed_fixed_and_random`) must give the same d columns. This example checks that bitwise, then times
//!
//! * `legacy`: d calls shaped like today's closure (a fresh `BTreeMap` of state leaves on every call, one width-1 pass),
//! * `reused`: d width-1 passes over a reused state-leaf template (what stage 3b would leave),
//! * `batched`: one width-d pass (stage 3c).
//!
//! On-demand only (`just first-order-sens-tape-bench`); `--output` writes a JSON report.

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

/// Column `j` of a joint-coordinate seed map, as the width-1 map the `sens` closure builds for `v = e_j`.
fn column(
    map: &BTreeMap<SemanticId, ForwardValue>,
    j: usize,
) -> BTreeMap<SemanticId, ForwardValue> {
    map.iter()
        .map(|(id, v)| {
            (
                id.clone(),
                ForwardValue {
                    value: v.value,
                    derivatives: vec![v.derivatives[j]],
                },
            )
        })
        .collect()
}

/// Derivative `k` of every compartment's right-hand side, written into `out`.
fn read_column(
    plan: &mantra_model::ExecutableModelPlan,
    scratch: &[ForwardValue],
    k: usize,
    out: &mut [f64],
) {
    for (c, slot) in out.iter_mut().enumerate() {
        *slot = plan.ode_tape_compartment(scratch, c).unwrap().derivatives[k];
    }
}

fn bits_of_column(
    plan: &mantra_model::ExecutableModelPlan,
    scratch: &[ForwardValue],
    n: usize,
    k: usize,
) -> Vec<u64> {
    let mut out = vec![0.0; n];
    read_column(plan, scratch, k, &mut out);
    out.iter().map(|v| v.to_bits()).collect()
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
    let state = |width: usize| -> BTreeMap<SemanticId, ForwardValue> {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                (
                    SemanticId(name.clone()),
                    ForwardValue::constant(x[i], width),
                )
            })
            .collect()
    };
    let fixed_cols: Vec<_> = (0..d).map(|j| column(&fixed_full, j)).collect();
    let random_cols: Vec<_> = (0..d).map(|j| column(&random_full, j)).collect();

    // Bitwise check: the width-d pass against the d width-1 passes.
    let mut scratch: Vec<ForwardValue> = Vec::new();
    plan.ode_tape_forward(&fixed_full, &random_full, &state(d), &mut scratch)
        .unwrap();
    let batched_cols: Vec<Vec<u64>> = (0..d)
        .map(|j| bits_of_column(&plan, &scratch, n, j))
        .collect();
    for (j, batched) in batched_cols.iter().enumerate() {
        plan.ode_tape_forward(&fixed_cols[j], &random_cols[j], &state(1), &mut scratch)
            .unwrap();
        assert_eq!(
            &bits_of_column(&plan, &scratch, n, 0),
            batched,
            "column {j}: width-1 and width-{d} passes differ"
        );
    }

    let mut sink = vec![0.0f64; n];
    let legacy = time(repeats, evaluations, || {
        for j in 0..d {
            let state_map: BTreeMap<SemanticId, ForwardValue> = names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    (
                        SemanticId(name.clone()),
                        ForwardValue::constant(black_box(x[i]), 1),
                    )
                })
                .collect();
            plan.ode_tape_forward(&fixed_cols[j], &random_cols[j], &state_map, &mut scratch)
                .unwrap();
            read_column(&plan, &scratch, 0, &mut sink);
        }
        black_box(&sink);
    });
    let state1 = state(1);
    let reused = time(repeats, evaluations, || {
        for j in 0..d {
            plan.ode_tape_forward(
                black_box(&fixed_cols[j]),
                black_box(&random_cols[j]),
                black_box(&state1),
                &mut scratch,
            )
            .unwrap();
            read_column(&plan, &scratch, 0, &mut sink);
        }
        black_box(&sink);
    });
    let state_d = state(d);
    let batched = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&fixed_full),
            black_box(&random_full),
            black_box(&state_d),
            &mut scratch,
        )
        .unwrap();
        read_column(&plan, &scratch, 0, &mut sink);
        black_box(&sink);
    });
    println!(
        "{path}: d = {d}, {n} compartments: legacy {legacy:.0} ns, reused template {reused:.0} ns, batched {batched:.0} ns per \
         sensitivity matrix (legacy/reused {:.2}x, reused/batched {:.2}x, legacy/batched {:.2}x)",
        legacy / reused,
        reused / batched,
        legacy / batched
    );
    if let Some(out) = output {
        let report = serde_json::json!({
            "issue": 256, "stage": "gate D, stage 3a", "model": path, "directions": d, "compartments": n,
            "repeats": repeats, "evaluations_per_repeat": evaluations,
            "legacy_ns_per_matrix": legacy, "reused_template_ns_per_matrix": reused, "batched_ns_per_matrix": batched,
            "legacy_over_reused": legacy / reused, "reused_over_batched": reused / batched, "legacy_over_batched": legacy / batched,
            "bitwise_identical_columns": true,
        });
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
}
