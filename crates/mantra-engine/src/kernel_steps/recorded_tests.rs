//! The one-compartment step, recorded (issue #425).
//!
//! The step is written once over `JetAlgebra`. Run over a carrier of recorded numbers it writes
//! the scalar program of the step; these tests hold that program to the bits of the same step
//! run over the scalar carrier, on every arm the step has, and hold a program run on inputs that
//! take another arm to stopping at its guard.

use mantra_model::lanes::recorded::{
    record, record_all_arms, Recorded, ScalarProgram, ScalarScratch,
};
use mantra_model::lanes::{JetAlgebra, LaneScalar};
use mantra_model::{FirstOrderFixed, FlatCarrier, SecondOrderFixed};

use super::one_compartment::{advance, OneCompartmentRates};
use super::Elapsed;

/// The step over any carrier, from flat entries to flat entries: `central`, `gut`,
/// `infusion_rate`, `cl`, `v` and (with a depot) `ka`, then the interval; returns `central` and
/// `gut` after it.
fn step<S, C>(entries: &[S], depot: bool) -> Vec<S>
where
    S: LaneScalar,
    C: JetAlgebra<Scalar = S> + FlatCarrier<S>,
{
    let at = |index: usize| C::from_entries(&entries[index * C::ENTRIES..]);
    let (mut central, mut gut, infusion_rate) = (at(0), at(1), at(2));
    let rates = OneCompartmentRates::new((at(3), at(4), depot.then(|| at(5))));
    let interval = entries[6 * C::ENTRIES];
    advance(
        &mut central,
        &mut gut,
        &infusion_rate,
        &Elapsed::Fixed(interval),
        &rates,
    );
    let mut out = Vec::new();
    central.push_entries(&mut out);
    gut.push_entries(&mut out);
    out
}

/// A deterministic stream of derivative entries.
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

/// Flat inputs of a step: each carrier's value from `values`, its derivative entries from the
/// stream (an infusion rate is a constant, as a dose record leaves it).
fn inputs(entries: usize, values: [f64; 6], interval: f64, seed: u64) -> Vec<f64> {
    let mut stream = Stream(seed);
    let mut out = Vec::new();
    for (index, value) in values.into_iter().enumerate() {
        out.push(value);
        for _ in 1..entries {
            out.push(if index == 2 { 0.0 } else { stream.next() });
        }
    }
    out.push(interval);
    out
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

struct Case {
    name: &'static str,
    /// `central`, `gut`, `infusion_rate`, `cl`, `v`, `ka`.
    values: [f64; 6],
    interval: f64,
    depot: bool,
}

const CASES: [Case; 7] = [
    Case {
        name: "oral, rates apart",
        values: [12.0, 40.0, 0.0, 2.0, 10.0, 1.5],
        interval: 1.5,
        depot: true,
    },
    Case {
        name: "oral, rates within the series band",
        values: [12.0, 40.0, 0.0, 2.0, 10.0, 0.25],
        interval: 1.5,
        depot: true,
    },
    Case {
        name: "oral with an infusion running",
        values: [12.0, 40.0, 3.0, 2.0, 10.0, 1.5],
        interval: 0.75,
        depot: true,
    },
    Case {
        name: "no depot",
        values: [12.0, 0.0, 0.0, 2.0, 10.0, 0.0],
        interval: 2.0,
        depot: false,
    },
    Case {
        name: "no depot, an infusion running",
        values: [12.0, 0.0, 3.0, 2.0, 10.0, 0.0],
        interval: 2.0,
        depot: false,
    },
    Case {
        name: "an interval of exactly zero",
        values: [12.0, 40.0, 3.0, 2.0, 10.0, 1.5],
        interval: 0.0,
        depot: true,
    },
    Case {
        name: "an infusion that ran and stopped, a negative-zero amount",
        values: [-0.0, 40.0, 0.0, 2.0, 10.0, 1.5],
        interval: 1.5,
        depot: true,
    },
];

fn recorded_step<C>(case: &Case, at: &[f64]) -> (ScalarProgram, Vec<f64>)
where
    C: JetAlgebra<Scalar = Recorded> + FlatCarrier<Recorded>,
{
    record(at, |numbers| step::<Recorded, C>(numbers, case.depot))
        .unwrap_or_else(|refusal| panic!("{}: {refusal}", case.name))
}

fn the_recorded_step_is_the_scalar_step<C, One>()
where
    C: JetAlgebra<Scalar = Recorded> + FlatCarrier<Recorded>,
    One: JetAlgebra<Scalar = f64> + FlatCarrier<f64>,
{
    assert_eq!(C::ENTRIES, One::ENTRIES);
    let mut scratch = ScalarScratch::default();
    let mut programs = Vec::new();
    for case in &CASES {
        let start = inputs(One::ENTRIES, case.values, case.interval, 7);
        let scalar = step::<f64, One>(&start, case.depot);
        let (program, values) = recorded_step::<C>(case, &start);
        assert_eq!(bits(&values), bits(&scalar), "{}: as recorded", case.name);
        // The same arm at other numbers: the program, not the recording, computes them.
        let mut moved_values = case.values;
        moved_values[0] *= 1.0625;
        moved_values[4] *= 0.96875;
        let moved = inputs(One::ENTRIES, moved_values, case.interval, 11);
        let mut outputs = vec![0.0; program.outputs.len()];
        assert!(
            program.evaluate(&moved, &mut outputs, &mut scratch),
            "{}: the same arm",
            case.name
        );
        assert_eq!(
            bits(&outputs),
            bits(&step::<f64, One>(&moved, case.depot)),
            "{}: at other numbers",
            case.name
        );
        programs.push((case, start, program));
    }
    // Every other case's inputs: the program stops at a guard, or the inputs take its arm and
    // it gives the scalar step's bits. It never returns another arm's numbers.
    let mut stopped = 0;
    for (case, _, program) in &programs {
        for (other, start, _) in &programs {
            if other.depot != case.depot {
                continue;
            }
            let mut outputs = vec![0.0; program.outputs.len()];
            if program.evaluate(start, &mut outputs, &mut scratch) {
                assert_eq!(
                    bits(&outputs),
                    bits(&step::<f64, One>(start, other.depot)),
                    "the program of `{}` on the inputs of `{}`",
                    case.name,
                    other.name
                );
            } else {
                stopped += 1;
            }
        }
    }
    // Control: the cases do take different arms.
    assert!(stopped >= 8, "{stopped} runs stopped at a guard");
}

#[test]
fn the_recorded_first_order_step_is_the_scalar_step_bit_for_bit() {
    the_recorded_step_is_the_scalar_step::<FirstOrderFixed<3, Recorded>, FirstOrderFixed<3>>();
}

#[test]
fn the_recorded_second_order_step_is_the_scalar_step_bit_for_bit() {
    the_recorded_step_is_the_scalar_step::<SecondOrderFixed<3, Recorded>, SecondOrderFixed<3>>();
}

#[test]
fn the_recorded_value_step_is_the_scalar_step_bit_for_bit() {
    the_recorded_step_is_the_scalar_step::<FirstOrderFixed<0, Recorded>, FirstOrderFixed<0>>();
}

/// The step recorded over every arm at one case's inputs is the scalar step at every case's:
/// one program with no guard, never stopped, whichever arm the inputs take. A recording that
/// followed its own arm would return that arm's numbers on the others' inputs, or stop.
fn the_every_arm_step_is_the_scalar_step_on_every_arm<C, One>()
where
    C: JetAlgebra<Scalar = Recorded> + FlatCarrier<Recorded>,
    One: JetAlgebra<Scalar = f64> + FlatCarrier<f64>,
{
    let mut scratch = ScalarScratch::default();
    for recorded in &CASES {
        let at = inputs(One::ENTRIES, recorded.values, recorded.interval, 7);
        let (program, values) =
            record_all_arms(&at, |numbers| step::<Recorded, C>(numbers, recorded.depot))
                .unwrap_or_else(|refusal| panic!("{}: {refusal}", recorded.name));
        assert_eq!(program.guards(), 0, "{}", recorded.name);
        assert_eq!(
            bits(&values),
            bits(&step::<f64, One>(&at, recorded.depot)),
            "{}: as recorded",
            recorded.name
        );
        for case in CASES.iter().filter(|case| case.depot == recorded.depot) {
            for seed in [7, 11] {
                let start = inputs(One::ENTRIES, case.values, case.interval, seed);
                let mut outputs = vec![0.0; program.outputs.len()];
                assert!(
                    program.evaluate(&start, &mut outputs, &mut scratch),
                    "recorded at `{}`, run at `{}`",
                    recorded.name,
                    case.name
                );
                assert_eq!(
                    bits(&outputs),
                    bits(&step::<f64, One>(&start, case.depot)),
                    "recorded at `{}`, run at `{}`",
                    recorded.name,
                    case.name
                );
            }
        }
    }
}

#[test]
fn the_every_arm_value_step_is_the_scalar_step_on_every_arm() {
    the_every_arm_step_is_the_scalar_step_on_every_arm::<
        FirstOrderFixed<0, Recorded>,
        FirstOrderFixed<0>,
    >();
}

#[test]
fn the_every_arm_first_order_step_is_the_scalar_step_on_every_arm() {
    the_every_arm_step_is_the_scalar_step_on_every_arm::<
        FirstOrderFixed<3, Recorded>,
        FirstOrderFixed<3>,
    >();
}

#[test]
fn the_every_arm_second_order_step_is_the_scalar_step_on_every_arm() {
    the_every_arm_step_is_the_scalar_step_on_every_arm::<
        SecondOrderFixed<3, Recorded>,
        SecondOrderFixed<3>,
    >();
}
