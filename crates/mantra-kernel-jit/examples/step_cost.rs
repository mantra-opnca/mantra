//! Issue #425: what one compiled one-compartment step costs against the engine's own step.
//!
//! Three ways to take the same steps, each from the same start through the same intervals:
//! the engine's step on its fixed carrier with the rates formed once (what a kernel program
//! runs), the recorded program compiled by Cranelift and called once per step, and the recorded
//! program interpreted. Every arm's final amounts are compared bit for bit before a time is
//! printed. Prints JSON.
//!
//!     cargo run --release -p mantra-kernel-jit --example step_cost

use std::time::Instant;

use mantra_engine::kernel_program::step_program::{OneCompartmentStep, StepOrder};
use mantra_kernel_jit::CompiledProgram;
use mantra_model::lanes::recorded::ScalarScratch;

fn start(steps: &OneCompartmentStep, depot: bool) -> Vec<f64> {
    let mut state = 425u64;
    let mut carrier = |value: f64, constant: bool| {
        let mut out = vec![value];
        for _ in 1..steps.entries() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let entry = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            out.push(if constant { 0.0 } else { entry * 0.125 });
        }
        out
    };
    let amounts = [
        carrier(12.0, false),
        carrier(40.0, false),
        carrier(0.0, true),
    ]
    .concat();
    let mut parameters = [carrier(2.0, false), carrier(10.0, false)].concat();
    if depot {
        parameters.extend(carrier(1.5, false));
    }
    let mut out = steps.rates(&parameters);
    out.push(0.0);
    out.extend(amounts);
    out
}

fn fastest(repeats: usize, mut run: impl FnMut() -> Vec<f64>) -> (f64, Vec<f64>) {
    let mut best = f64::INFINITY;
    let mut last = Vec::new();
    for _ in 0..repeats {
        let begun = Instant::now();
        last = run();
        best = best.min(begun.elapsed().as_secs_f64());
    }
    (best, last)
}

fn main() {
    let count = 200_000;
    // Intervals that do not recur, so that the engine's step computes its factors each time, as
    // a subject's sparse samples make it; and the same number of steps on two intervals in
    // turn, where the engine reads its memo.
    let distinct: Vec<f64> = (0..count).map(|step| 1.5 + 1.0e-7 * step as f64).collect();
    let recurring: Vec<f64> = vec![1.5; count];
    // Intervals so short that `(ka - k) t` is inside the series band: the step's rare arm,
    // which sums a series where the others subtract two exponentials.
    let series: Vec<f64> = (0..count).map(|step| 0.01 + 1.0e-7 * step as f64).collect();
    let mut rows = Vec::new();
    for (name, order) in [
        ("value", StepOrder::First(0)),
        ("first order, 3 coordinates", StepOrder::First(3)),
        ("first order, 6 coordinates", StepOrder::First(6)),
        ("second order, 3 coordinates", StepOrder::Second(3)),
        ("second order, 6 coordinates", StepOrder::Second(6)),
    ] {
        let depot = true;
        let steps = OneCompartmentStep::new(order, depot).unwrap();
        let at = start(&steps, depot);
        let interval_at = steps.interval_inputs() - 1;
        for (intervals_name, intervals) in [
            ("distinct", &distinct),
            ("recurring", &recurring),
            ("series arm", &series),
        ] {
            let mut first = at.clone();
            first[interval_at] = intervals[0];
            let (program, _) = steps.record(&first).unwrap();
            let begun = Instant::now();
            let compiled = CompiledProgram::compile(&program).unwrap();
            let compile_seconds = begun.elapsed().as_secs_f64();
            let (engine_seconds, engine) = fastest(5, || steps.steps(&at, intervals));
            let (compiled_seconds, jit) = fastest(5, || {
                let mut current = at.clone();
                let mut outputs = vec![0.0; steps.outputs()];
                for &interval in intervals {
                    current[interval_at] = interval;
                    assert!(
                        compiled.evaluate(&current, &mut outputs),
                        "a guard stopped the step"
                    );
                    current[interval_at + 1..][..outputs.len()].copy_from_slice(&outputs);
                }
                outputs
            });
            // The step over every arm: one program with no guard, both sides of each decision
            // computed and selected.
            let (every_arm, _) = steps.record_all_arms(&first).unwrap();
            assert_eq!(every_arm.guards(), 0);
            let every_arm_compiled = CompiledProgram::compile(&every_arm).unwrap();
            let (every_arm_seconds, every_arm_result) = fastest(5, || {
                let mut current = at.clone();
                let mut outputs = vec![0.0; steps.outputs()];
                for &interval in intervals {
                    current[interval_at] = interval;
                    assert!(every_arm_compiled.evaluate(&current, &mut outputs));
                    current[interval_at + 1..][..outputs.len()].copy_from_slice(&outputs);
                }
                outputs
            });
            let mut scratch = ScalarScratch::default();
            let (interpreted_seconds, interpreted) = fastest(2, || {
                let mut current = at.clone();
                let mut outputs = vec![0.0; steps.outputs()];
                for &interval in intervals.iter() {
                    current[interval_at] = interval;
                    assert!(program.evaluate(&current, &mut outputs, &mut scratch));
                    current[interval_at + 1..][..outputs.len()].copy_from_slice(&outputs);
                }
                outputs
            });
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&jit),
                bits(&engine),
                "{name}, {intervals_name}: compiled"
            );
            assert_eq!(
                bits(&every_arm_result),
                bits(&engine),
                "{name}, {intervals_name}: every arm"
            );
            assert_eq!(
                bits(&interpreted),
                bits(&engine),
                "{name}, {intervals_name}: interpreted"
            );
            let per_step = |seconds: f64| seconds / count as f64 * 1.0e9;
            rows.push(format!(
                "{{\"order\": \"{name}\", \"intervals\": \"{intervals_name}\", \"operations\": {}, \"guards\": {}, \
                 \"compile_milliseconds\": {:.3}, \"engine_nanoseconds\": {:.1}, \"compiled_nanoseconds\": {:.1}, \
                 \"interpreted_nanoseconds\": {:.1}, \"compiled_over_engine\": {:.3}, \
                 \"every_arm_operations\": {}, \"every_arm_nanoseconds\": {:.1}}}",
                program.ops.len(),
                program.guards(),
                compile_seconds * 1.0e3,
                per_step(engine_seconds),
                per_step(compiled_seconds),
                per_step(interpreted_seconds),
                engine_seconds / compiled_seconds,
                every_arm.ops.len(),
                per_step(every_arm_seconds),
            ));
        }
    }
    println!("[\n {}\n]", rows.join(",\n "));
}
