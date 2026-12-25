//! Gate 1 of the device work (issue #425): recorded programs on a CUDA device against the
//! interpreter, bit for bit.
//!
//! `gate ode SUBJECTS DRAWS` runs the example library's batched `generic_ode` items on the device
//! against the engine's own, and times both.
//!
//! `gate functions|steps|tapes POINTS [PART PARTS]` runs every `PARTS`-th case from `PART`, so
//! that parts can run side by side. It prints one JSON line per case and a last one with the
//! totals, and exits 1 where any bit differs.

#[path = "../support/ode_items.rs"]
mod ode_items;
#[path = "../support/programs.rs"]
mod programs;

use std::sync::Arc;
use std::time::Instant;

use mantra_kernel_cuda::device::{Device, DeviceError, DeviceOdeSolver};
use mantra_model::lanes::recorded::ScalarScratch;
use mantra_model::GenericOdeSolverMethod;
use programs::same;

fn open() -> Device {
    Device::open().unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    })
}

fn ode(subjects: usize, draws: usize) {
    let solver = Arc::new(DeviceOdeSolver::new(open()));
    let (mut solved, mut different) = (0, 0);
    for (pair, method) in [
        ("tsit45_jet", GenericOdeSolverMethod::Tsit45Jet),
        ("vern7_jet", GenericOdeSolverMethod::Vern7Jet),
    ] {
        for outcome in ode_items::outcomes(solver.clone(), method, subjects, draws) {
            different += outcome.different;
            let on_device = outcome.report.as_ref().map_or(0, |report| report.solved);
            solved += on_device;
            println!(
                "{{\"case\":{:?},\"pair\":{pair:?},\"items\":{},\"on_device\":{on_device},\"different\":{},\"first_seconds\":{:.4},\"again_seconds\":{:.4},\"engine_seconds\":{:.4},\"report\":{:?}}}",
                outcome.package,
                outcome.items,
                outcome.different,
                outcome.first,
                outcome.again,
                outcome.engine,
                format!("{:?}", outcome.report),
            );
        }
    }
    println!("{{\"total\":\"ode\",\"on_device\":{solved},\"different\":{different}}}");
    if different > 0 || solved == 0 {
        std::process::exit(1);
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let number = |at: usize, otherwise: usize| {
        arguments
            .get(at)
            .map_or(otherwise, |text| text.parse().expect("a count"))
    };
    let (points, part, parts) = (number(1, 1000), number(2, 0), number(3, 1));
    if arguments.first().is_some_and(|mode| mode == "ode") {
        return ode(points, number(2, 64));
    }
    let cases = match arguments.first().map(String::as_str) {
        Some("functions") => programs::functions(points),
        Some("steps") => programs::steps(points),
        Some("tapes") => programs::tapes(&[0, 3, 7], points),
        _ => panic!("gate functions|steps|tapes POINTS [PART PARTS]"),
    };
    let device = open();
    let mut scratch = ScalarScratch::default();
    let (mut ran, mut refused, mut equal, mut stopped, mut different) = (0, 0, 0u64, 0u64, 0u64);
    for case in cases.iter().skip(part).step_by(parts) {
        let started = Instant::now();
        let program = match device.compile(&case.program) {
            Ok(program) => program,
            Err(DeviceError::Refused(refusal)) => {
                refused += 1;
                println!("{{\"case\":{:?},\"refused\":\"{refusal}\"}}", case.name);
                continue;
            }
            Err(error) => panic!("{}: {error}", case.name),
        };
        let compile = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let run = device
            .run(&program, &case.inputs, case.points)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let device_seconds = started.elapsed().as_secs_f64();
        let (mut here, mut stops, mut first) = (0u64, 0u64, None);
        let mut expected = vec![0.0; case.program.outputs.len()];
        for point in 0..case.points {
            let at: Vec<f64> = (0..case.program.inputs)
                .map(|input| case.inputs[input * case.points + point])
                .collect();
            let held = case.program.evaluate(&at, &mut expected, &mut scratch);
            // The device may stop where the interpreter goes on (an angle past the ported
            // reduction, which it counts); never the other way.
            let past = case.name.starts_with("Sin") || case.name.starts_with("Cos");
            let agree = if run.held[point] == 0 {
                stops += 1;
                !held || (past && at[0].abs() > 1.0e6)
            } else {
                held && expected
                    .iter()
                    .enumerate()
                    .all(|(output, &value)| same(run.outputs[output * case.points + point], value))
            };
            if !agree {
                here += 1;
                first.get_or_insert_with(|| format!("{at:?}"));
            }
        }
        ran += 1;
        equal += case.points as u64 - stops - here;
        stopped += stops;
        different += here;
        println!(
            "{{\"case\":{:?},\"operations\":{},\"points\":{},\"stopped\":{stops},\"different\":{here},\"first_difference\":{:?},\"compile_seconds\":{compile:.4},\"run_seconds\":{device_seconds:.4}}}",
            case.name,
            case.program.ops.len(),
            case.points,
            first.unwrap_or_default(),
        );
    }
    println!(
        "{{\"total\":{:?},\"device\":{:?},\"part\":{part},\"parts\":{parts},\"cases\":{ran},\"refused\":{refused},\"equal\":{equal},\"stopped\":{stopped},\"different\":{different}}}",
        arguments[0],
        device.name(),
    );
    if different > 0 || ran == 0 {
        std::process::exit(1);
    }
}
