//! Issue #256, jet right-hand-side micro-wins: one `generic_ode` tape pass over `ForwardValue` against `FirstOrderFixed<W>`, with
//! the leaves as id-keyed maps (today's entry) and as slices in the tape's own order (`ode_tape_forward_indexed`).
//!
//! Usage: first_order_fixed_bench MODEL_TEMPLATE.json [--repeats 5] [--evaluations 200000]
//!
//! Two widths, the two the first-order solve runs: `1` (a `J s_i` pass at an arbitrary tangent, the fallback `jac` closure) and
//! `n + d` (`FirstOrderSensColumns`, one pass per distinct state: the Jacobian columns and the sensitivity matrix together; `n`
//! compartments and `d = 6` joint coordinates in both `generic_ode` benchmark cases, so 8). State leaves carry a unit tangent in their
//! own slot and parameter leaves their seed, as in `FirstOrderSensColumns::new`. The two carriers are checked bit-equal on every
//! compartment before anything is timed. On-demand only; `--output` writes a JSON report.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use mantra_model::{
    load_model_package, ExecutableModelPlan, FirstOrderFixed, ForwardValue, SemanticId,
};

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

struct Widths {
    width: usize,
    forward_map: f64,
    forward_indexed: f64,
    fixed_map: f64,
    fixed_indexed: f64,
}

fn run<const W: usize>(
    plan: &ExecutableModelPlan,
    values: &(BTreeMap<SemanticId, f64>, BTreeMap<SemanticId, f64>),
    names: &[String],
    repeats: usize,
    evaluations: usize,
) -> Widths {
    let n = names.len();
    // Parameter leaf `k` seeds slot `n + (k mod (W - n))` when the pass is wide enough, else carries a constant.
    let seeded = |m: &BTreeMap<SemanticId, f64>| -> BTreeMap<SemanticId, ForwardValue> {
        m.iter()
            .enumerate()
            .map(|(k, (id, v))| {
                let mut derivatives = vec![0.0; W];
                if W > n {
                    derivatives[n + k % (W - n)] = 1.0 + 0.1 * k as f64;
                }
                (
                    id.clone(),
                    ForwardValue {
                        value: *v,
                        derivatives,
                    },
                )
            })
            .collect()
    };
    let (fixed, random) = (seeded(&values.0), seeded(&values.1));
    let state: BTreeMap<SemanticId, ForwardValue> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let mut derivatives = vec![0.0; W];
            derivatives[i % W] = 1.0;
            (
                SemanticId(name.clone()),
                ForwardValue {
                    value: 0.9 + 0.17 * i as f64,
                    derivatives,
                },
            )
        })
        .collect();
    let to_fixed =
        |m: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, FirstOrderFixed<W>> {
            m.iter()
                .map(|(k, v)| (k.clone(), FirstOrderFixed::<W>::from_forward(v)))
                .collect()
        };
    let (ffixed, frandom, fstate) = (to_fixed(&fixed), to_fixed(&random), to_fixed(&state));

    let mut fv_scratch: Vec<ForwardValue> = Vec::new();
    let mut ff_scratch: Vec<FirstOrderFixed<W>> = Vec::new();
    plan.ode_tape_forward(&fixed, &random, &state, &mut fv_scratch)
        .unwrap();
    plan.ode_tape_forward(&ffixed, &frandom, &fstate, &mut ff_scratch)
        .unwrap();
    for c in 0..n {
        let a = plan.ode_tape_compartment(&fv_scratch, c).unwrap();
        let b = plan
            .ode_tape_compartment(&ff_scratch, c)
            .unwrap()
            .to_forward();
        let bits = |x: &ForwardValue| -> Vec<u64> {
            std::iter::once(x.value.to_bits())
                .chain(x.derivatives.iter().map(|d| d.to_bits()))
                .collect()
        };
        assert_eq!(
            bits(a),
            bits(&b),
            "compartment {c} differs between the carriers at width {W}"
        );
    }

    let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids().unwrap();
    let pick = |m: &BTreeMap<SemanticId, ForwardValue>, ids: &[SemanticId]| -> Vec<ForwardValue> {
        ids.iter().map(|id| m[id].clone()).collect()
    };
    let (i_fixed, i_random, i_state) = (
        pick(&fixed, fixed_ids),
        pick(&random, random_ids),
        pick(&state, state_ids),
    );
    let pick_ff = |m: &BTreeMap<SemanticId, FirstOrderFixed<W>>,
                   ids: &[SemanticId]|
     -> Vec<FirstOrderFixed<W>> { ids.iter().map(|id| m[id]).collect() };
    let (j_fixed, j_random, j_state) = (
        pick_ff(&ffixed, fixed_ids),
        pick_ff(&frandom, random_ids),
        pick_ff(&fstate, state_ids),
    );

    let forward_map = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&fixed),
            black_box(&random),
            black_box(&state),
            &mut fv_scratch,
        )
        .unwrap();
        black_box(&fv_scratch);
    });
    let forward_indexed = time(repeats, evaluations, || {
        plan.ode_tape_forward_indexed(
            black_box(&i_fixed),
            black_box(&i_random),
            black_box(&i_state),
            &mut fv_scratch,
        )
        .unwrap();
        black_box(&fv_scratch);
    });
    let fixed_map = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&ffixed),
            black_box(&frandom),
            black_box(&fstate),
            &mut ff_scratch,
        )
        .unwrap();
        black_box(&ff_scratch);
    });
    let fixed_indexed = time(repeats, evaluations, || {
        plan.ode_tape_forward_indexed(
            black_box(&j_fixed),
            black_box(&j_random),
            black_box(&j_state),
            &mut ff_scratch,
        )
        .unwrap();
        black_box(&ff_scratch);
    });
    Widths {
        width: W,
        forward_map,
        forward_indexed,
        fixed_map,
        fixed_indexed,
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
    let (repeats, evaluations) = (flag("--repeats", 5), flag("--evaluations", 200_000));
    let output = args
        .iter()
        .position(|a| a == "--output")
        .map(|i| args[i + 1].clone());
    let plan = load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let names = plan.kernel.compartment_names();
    let values = (
        plan.model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.value))
            .collect::<BTreeMap<_, _>>(),
        plan.eta_ids
            .iter()
            .map(|id| (id.clone(), 0.0))
            .collect::<BTreeMap<_, _>>(),
    );
    let n = names.len();
    let wide = n + 6;
    let rows = vec![
        run::<1>(&plan, &values, &names, repeats, evaluations),
        match wide {
            8 => run::<8>(&plan, &values, &names, repeats, evaluations),
            other => panic!("pass width {other} has no instantiation in this bench"),
        },
    ];
    let mut report = Vec::new();
    for r in &rows {
        println!(
            "{path}: width {}: ForwardValue {:.0} ns (indexed {:.0}), FirstOrderFixed {:.0} ns (indexed {:.0}); fixed over ForwardValue {:.2}x, both changes {:.2}x",
            r.width, r.forward_map, r.forward_indexed, r.fixed_map, r.fixed_indexed,
            r.forward_map / r.fixed_map, r.forward_map / r.fixed_indexed
        );
        report.push(serde_json::json!({
            "width": r.width, "forward_value_map_ns": r.forward_map, "forward_value_indexed_ns": r.forward_indexed,
            "fixed_map_ns": r.fixed_map, "fixed_indexed_ns": r.fixed_indexed,
            "bitwise_identical_carriers": true,
        }));
    }
    if let Some(out) = output {
        let report = serde_json::json!({
            "issue": 256, "stage": "jet right-hand-side micro-wins, first-order tape pass", "model": path,
            "repeats": repeats, "evaluations_per_repeat": evaluations, "compartments": n, "widths": report,
        });
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
}
