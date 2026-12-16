//! The engine's one-compartment step, compiled (issue #425): every arm the step has, at value,
//! first and second order, against the engine's own step on other numbers of the same arm; and a
//! compiled arm given another arm's numbers stops at its guard.

use mantra_engine::kernel_program::step_program::{OneCompartmentStep, StepOrder};
use mantra_kernel_jit::CompiledProgram;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// A step's inputs at `[central, gut, infusion_rate, cl, v, ka]` and `interval`, in the step's
/// layout: the rates, the interval, the amounts.
fn inputs(
    steps: &OneCompartmentStep,
    depot: bool,
    values: [f64; 6],
    interval: f64,
    seed: u64,
) -> Vec<f64> {
    let mut stream = Stream(seed);
    let mut carrier = |value: f64, constant: bool| {
        let mut out = vec![value];
        for _ in 1..steps.entries() {
            let entry = stream.next();
            out.push(if constant { 0.0 } else { entry });
        }
        out
    };
    let [central, gut, infusion, cl, v, ka] = values;
    let amounts = [
        carrier(central, false),
        carrier(gut, false),
        carrier(infusion, true),
    ]
    .concat();
    let mut parameters = [carrier(cl, false), carrier(v, false)].concat();
    if depot {
        parameters.extend(carrier(ka, false));
    }
    let mut out = steps.rates(&parameters);
    out.push(interval);
    out.extend(amounts);
    out
}

struct Arm {
    name: &'static str,
    values: [f64; 6],
    interval: f64,
}

const ARMS: [Arm; 5] = [
    Arm {
        name: "rates apart",
        values: [12.0, 40.0, 0.0, 2.0, 10.0, 1.5],
        interval: 1.5,
    },
    Arm {
        name: "rates within the series band",
        values: [12.0, 40.0, 0.0, 2.0, 10.0, 0.25],
        interval: 1.5,
    },
    Arm {
        name: "an infusion running",
        values: [12.0, 40.0, 3.0, 2.0, 10.0, 1.5],
        interval: 0.75,
    },
    Arm {
        name: "an interval of exactly zero",
        values: [12.0, 40.0, 3.0, 2.0, 10.0, 1.5],
        interval: 0.0,
    },
    Arm {
        name: "a negative-zero amount",
        values: [-0.0, 40.0, 0.0, 2.0, 10.0, 1.5],
        interval: 1.5,
    },
];

#[test]
fn a_compiled_step_is_the_engines_step_on_every_arm() {
    let (mut held, mut stopped) = (0, 0);
    for order in [
        StepOrder::First(0),
        StepOrder::First(3),
        StepOrder::First(6),
        StepOrder::Second(3),
    ] {
        for depot in [true, false] {
            let steps = OneCompartmentStep::new(order, depot).unwrap();
            let compiled: Vec<CompiledProgram> = ARMS
                .iter()
                .map(|arm| {
                    let at = inputs(&steps, depot, arm.values, arm.interval, 7);
                    let (program, recorded) = steps.record(&at).unwrap();
                    let compiled = CompiledProgram::compile(&program).unwrap();
                    let mut outputs = vec![0.0; steps.outputs()];
                    assert!(
                        compiled.evaluate(&at, &mut outputs),
                        "{}: as recorded",
                        arm.name
                    );
                    assert_eq!(
                        bits(&outputs),
                        bits(&recorded),
                        "{order:?} {}: as recorded",
                        arm.name
                    );
                    compiled
                })
                .collect();
            // Every compiled arm at every arm's numbers, moved off the recorded point: the
            // engine's step, or a stop. Never another arm's numbers.
            for (arm, program) in ARMS.iter().zip(&compiled) {
                for other in &ARMS {
                    let mut values = other.values;
                    values[1] *= 1.0625;
                    values[4] *= 0.96875;
                    let at = inputs(&steps, depot, values, other.interval, 11);
                    let mut outputs = vec![0.0; steps.outputs()];
                    if program.evaluate(&at, &mut outputs) {
                        assert_eq!(
                            bits(&outputs),
                            bits(&steps.step(&at)),
                            "{order:?}, depot {depot}: the program of `{}` at `{}`",
                            arm.name,
                            other.name
                        );
                        held += 1;
                    } else {
                        stopped += 1;
                    }
                }
            }
        }
    }
    // Controls: every arm's own numbers hold (5 arms x 8 shapes at least), and arms differ.
    assert!(held >= 40, "{held} runs held");
    assert!(stopped >= 40, "{stopped} runs stopped at a guard");
}
