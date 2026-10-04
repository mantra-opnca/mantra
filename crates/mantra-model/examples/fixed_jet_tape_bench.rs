//! Issue #256, gate D stage 2a: one `generic_ode` tape evaluation, dynamic-width against fixed-width second-order jets.
//!
//! Usage: fixed_jet_tape_bench MODEL_TEMPLATE.json [--repeats 5] [--evaluations 200000]
//!
//! Compiles the model, seeds the eta coordinate (width = number of etas), seeds every compartment with a smooth non-trivial
//! (value, gradient, Hessian), and times `ExecutableModelPlan::ode_tape_forward` (the whole tape, leaf lookups included)
//! with `SecondOrderDual` and with `SecondOrderFixed<N>`. Checks first that the two produce the same bits for every
//! compartment derivative, then reports nanoseconds per evaluation (best of `--repeats`). It also times
//! `ode_tape_forward_indexed` (the leaves as slices in the tape's own order, issue #256) for both carriers, after checking
//! it is bit-equal to the map entry.
//!
//! On-demand only (`just fixed-jet-tape-bench`); writes validation/generic_ode_speed/reports/fixed_jet_tape_bench.json when
//! `--output` is given.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use mantra_model::{load_model_package, DualNumber, SecondOrderDual, SecondOrderFixed, SemanticId};

fn seeded_state(n: usize, salt: f64) -> SecondOrderDual {
    let mut dual = SecondOrderDual::constant(0.9 + 0.17 * salt, n);
    for i in 0..n {
        dual.gradient[i] = 0.05 * (i as f64 + 1.0) + 0.01 * salt;
        for j in 0..n {
            dual.hessian[i][j] = 0.002 * ((i + 1) * (j + 2)) as f64 + 0.001 * salt;
        }
    }
    dual
}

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

fn run<const N: usize>(
    plan: &mantra_model::ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    states: &BTreeMap<SemanticId, SecondOrderDual>,
    repeats: usize,
    evaluations: usize,
) -> (f64, f64, f64, f64, usize) {
    let to_fixed =
        |m: &BTreeMap<SemanticId, SecondOrderDual>| -> BTreeMap<SemanticId, SecondOrderFixed<N>> {
            m.iter()
                .map(|(k, v)| (k.clone(), SecondOrderFixed::<N>::from_dynamic(v)))
                .collect()
        };
    let (ffixed, frandom, fstates) = (to_fixed(fixed), to_fixed(random), to_fixed(states));
    let mut dynamic_scratch: Vec<SecondOrderDual> = Vec::new();
    let mut fixed_scratch: Vec<SecondOrderFixed<N>> = Vec::new();
    plan.ode_tape_forward(fixed, random, states, &mut dynamic_scratch)
        .unwrap();
    plan.ode_tape_forward(&ffixed, &frandom, &fstates, &mut fixed_scratch)
        .unwrap();
    let compartments = plan.kernel.compartment_names().len();
    for c in 0..compartments {
        let d = plan.ode_tape_compartment(&dynamic_scratch, c).unwrap();
        let f = plan
            .ode_tape_compartment(&fixed_scratch, c)
            .unwrap()
            .to_dynamic();
        let bits = |x: &SecondOrderDual| {
            let mut v = vec![x.value.to_bits()];
            v.extend(x.gradient.iter().map(|g| g.to_bits()));
            v.extend(x.hessian.as_flat().iter().map(|h| h.to_bits()));
            v
        };
        assert_eq!(
            bits(d),
            bits(&f),
            "compartment {c} differs between the dynamic and fixed jets"
        );
    }
    let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids().unwrap();
    let slice_of = |m: &BTreeMap<SemanticId, SecondOrderDual>,
                    ids: &[SemanticId]|
     -> Vec<SecondOrderDual> { ids.iter().map(|id| m[id].clone()).collect() };
    let (dyn_fixed, dyn_random, dyn_state) = (
        slice_of(fixed, fixed_ids),
        slice_of(random, random_ids),
        slice_of(states, state_ids),
    );
    let fixed_slice_of = |m: &BTreeMap<SemanticId, SecondOrderFixed<N>>,
                          ids: &[SemanticId]|
     -> Vec<SecondOrderFixed<N>> { ids.iter().map(|id| m[id]).collect() };
    let (fx_fixed, fx_random, fx_state) = (
        fixed_slice_of(&ffixed, fixed_ids),
        fixed_slice_of(&frandom, random_ids),
        fixed_slice_of(&fstates, state_ids),
    );
    let mut indexed_dynamic_scratch: Vec<SecondOrderDual> = Vec::new();
    let mut indexed_fixed_scratch: Vec<SecondOrderFixed<N>> = Vec::new();
    plan.ode_tape_forward_indexed(
        &dyn_fixed,
        &dyn_random,
        &dyn_state,
        &mut indexed_dynamic_scratch,
    )
    .unwrap();
    plan.ode_tape_forward_indexed(&fx_fixed, &fx_random, &fx_state, &mut indexed_fixed_scratch)
        .unwrap();
    for c in 0..compartments {
        let bits = |x: &SecondOrderDual| {
            let mut v = vec![x.value.to_bits()];
            v.extend(x.gradient.iter().map(|g| g.to_bits()));
            v.extend(x.hessian.as_flat().iter().map(|h| h.to_bits()));
            v
        };
        assert_eq!(
            bits(plan.ode_tape_compartment(&dynamic_scratch, c).unwrap()),
            bits(
                plan.ode_tape_compartment(&indexed_dynamic_scratch, c)
                    .unwrap()
            ),
            "compartment {c} differs between the map and indexed entries (dynamic)"
        );
        assert_eq!(
            bits(
                &plan
                    .ode_tape_compartment(&fixed_scratch, c)
                    .unwrap()
                    .to_dynamic()
            ),
            bits(
                &plan
                    .ode_tape_compartment(&indexed_fixed_scratch, c)
                    .unwrap()
                    .to_dynamic()
            ),
            "compartment {c} differs between the map and indexed entries (fixed)"
        );
    }
    let indexed_dynamic = time(repeats, evaluations, || {
        plan.ode_tape_forward_indexed(
            black_box(&dyn_fixed),
            black_box(&dyn_random),
            black_box(&dyn_state),
            &mut indexed_dynamic_scratch,
        )
        .unwrap();
        black_box(&indexed_dynamic_scratch);
    });
    let indexed_fixed = time(repeats, evaluations, || {
        plan.ode_tape_forward_indexed(
            black_box(&fx_fixed),
            black_box(&fx_random),
            black_box(&fx_state),
            &mut indexed_fixed_scratch,
        )
        .unwrap();
        black_box(&indexed_fixed_scratch);
    });
    let dynamic = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(fixed),
            black_box(random),
            black_box(states),
            &mut dynamic_scratch,
        )
        .unwrap();
        black_box(&dynamic_scratch);
    });
    let fixed_ns = time(repeats, evaluations, || {
        plan.ode_tape_forward(
            black_box(&ffixed),
            black_box(&frandom),
            black_box(&fstates),
            &mut fixed_scratch,
        )
        .unwrap();
        black_box(&fixed_scratch);
    });
    (
        dynamic,
        fixed_ns,
        indexed_dynamic,
        indexed_fixed,
        compartments,
    )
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
    let eta = vec![0.0; plan.eta_ids.len()];
    let (fixed, random) = plan.seed_eta_second_order(&eta, None, None, None, &[]);
    let n = eta.len();
    let states: BTreeMap<SemanticId, SecondOrderDual> = plan
        .kernel
        .compartment_names()
        .into_iter()
        .enumerate()
        .map(|(i, name)| (SemanticId(name), seeded_state(n, i as f64)))
        .collect();
    let (dynamic, fixed_ns, indexed_dynamic, indexed_fixed, compartments) = match n {
        1 => run::<1>(&plan, &fixed, &random, &states, repeats, evaluations),
        2 => run::<2>(&plan, &fixed, &random, &states, repeats, evaluations),
        3 => run::<3>(&plan, &fixed, &random, &states, repeats, evaluations),
        4 => run::<4>(&plan, &fixed, &random, &states, repeats, evaluations),
        5 => run::<5>(&plan, &fixed, &random, &states, repeats, evaluations),
        6 => run::<6>(&plan, &fixed, &random, &states, repeats, evaluations),
        _ => panic!("width {n} has no instantiation in this bench"),
    };
    println!(
        "{path}: width {n}, {compartments} compartments: dynamic {dynamic:.0} ns, fixed {fixed_ns:.0} ns per tape evaluation ({:.2}x)",
        dynamic / fixed_ns
    );
    println!(
        "  indexed leaves: dynamic {indexed_dynamic:.0} ns ({:.2}x of the map entry), fixed {indexed_fixed:.0} ns ({:.2}x of the map entry)",
        dynamic / indexed_dynamic,
        fixed_ns / indexed_fixed
    );
    if let Some(out) = output {
        let report = serde_json::json!({
            "issue": 256, "stage": "gate D, stage 2a", "model": path, "width": n, "compartments": compartments,
            "repeats": repeats, "evaluations_per_repeat": evaluations,
            "dynamic_ns_per_evaluation": dynamic, "fixed_ns_per_evaluation": fixed_ns, "speedup": dynamic / fixed_ns,
            "indexed_dynamic_ns_per_evaluation": indexed_dynamic, "indexed_fixed_ns_per_evaluation": indexed_fixed,
            "bitwise_identical_compartment_derivatives": true,
        });
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
}
