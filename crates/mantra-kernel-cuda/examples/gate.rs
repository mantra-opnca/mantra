//! Gate 1 of the device work (issue #425): recorded programs on a CUDA device against the
//! interpreter, bit for bit.
//!
//! `gate ode SUBJECTS DRAWS` runs the example library's batched `generic_ode` items on the device
//! against the engine's own, and times both.
//!
//! `gate values SUBJECTS DRAWS DOSES` runs whole one-compartment items (issue #480) of synthetic
//! subjects with about a dose a day at irregular times, against the engine's own on every thread,
//! and times one of many small batches of one item a subject.
//!
//! `gate functions|steps|tapes POINTS [PART PARTS]` runs every `PARTS`-th case from `PART`, so
//! that parts can run side by side. It prints one JSON line per case and a last one with the
//! totals, and exits 1 where any bit differs.

#[path = "../../support/closed_form_items.rs"]
mod closed_form_items;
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

fn values(subjects: usize, draws: usize, doses: usize) {
    use mantra_engine::kernel_program::SubjectValue;
    use mantra_engine::value_batch::{ValueBatch, ValueLane};
    let device = Arc::new(open());
    let solver = Default::default();
    let (mut solved, mut different) = (0, 0);
    for (law, mixed) in [
        ("combined", false),
        ("additive", true),
        ("proportional", true),
        ("combined", true),
        ("lognormal", true),
        ("two endpoints", true),
    ] {
        let records = closed_form_items::Records {
            doses,
            samples: 24,
            mixed,
            two_endpoints: law == "two endpoints",
        };
        let population = closed_form_items::population(subjects, records, 17);
        let plan = closed_form_items::plan(law, law == "additive");
        let bound: Vec<_> = population
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let count = subjects * draws;
        let width = plan.eta_ids.len();
        let effects = closed_form_items::effects(count, width, 23);
        let backend = Arc::new(mantra_kernel_cuda::value_device::DeviceValues::new(
            Arc::clone(&device),
        ));
        let mut lap = Instant::now();
        let mut seconds = || {
            std::mem::replace(&mut lap, Instant::now())
                .elapsed()
                .as_secs_f64()
        };
        let batch = ValueBatch::new(backend, &plan, solver)
            .unwrap_or_else(|refusal| panic!("{law}: {refusal}"));
        let pairs: Vec<_> = bound.iter().zip(&population).collect();
        let tables = batch.tables(&pairs);
        let lanes: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(table, (plan, subject))| ValueLane {
                plan,
                subject,
                table,
            })
            .collect();
        let lanes = batch.lanes(&tables, lanes);
        let items: Vec<u32> = (0..count).map(|item| (item / draws) as u32).collect();
        let prepared = seconds();
        let (first, _) = batch.evaluate(&lanes, &items, &effects);
        let first_in = seconds();
        let (again, report) = batch.evaluate(&lanes, &items, &effects);
        let again_in = seconds();
        // A sampler's proposal step: one item a subject, a batch at a time.
        let small: Vec<u32> = (0..subjects as u32).collect();
        for _ in 0..50 {
            batch.evaluate(&lanes, &small, &effects[..subjects * width]);
        }
        let small_in = seconds() / 50.0;
        // One program per subject, as a sampler's own draws are evaluated.
        let of_subject: Vec<usize> = (0..subjects).collect();
        let engine: Vec<f64> = mantra_exec::map(mantra_exec::Axis::Subject, &of_subject, |&s| {
            let mut value = SubjectValue::of_bound_plan(&bound[s], &population[s], solver);
            (s * draws..(s + 1) * draws)
                .map(|i| {
                    let eta = &effects[i * width..(i + 1) * width];
                    value.observation_nll(eta).unwrap_or(f64::NAN)
                })
                .collect::<Vec<f64>>()
        })
        .concat();
        let engine_in = seconds();
        let unlike = (0..count)
            .filter(|&i| {
                let bits = |found: &mantra_types::Result<f64>| {
                    found
                        .as_ref()
                        .map_or(f64::NAN.to_bits(), |value| value.to_bits())
                };
                bits(&first[i]) != engine[i].to_bits() || bits(&again[i]) != engine[i].to_bits()
            })
            .count();
        different += unlike;
        solved += report.solved;
        println!(
            "{{\"case\":\"{law}{}\",\"items\":{count},\"steps\":{},\"on_device\":{},\"different\":{unlike},\"prepare_seconds\":{prepared:.4},\"first_seconds\":{first_in:.4},\"again_seconds\":{again_in:.4},\"engine_seconds\":{engine_in:.4},\"small_batch_seconds\":{small_in:.6},\"report\":{:?}}}",
            if mixed { " mixed" } else { "" },
            tables.steps.len(),
            report.solved,
            format!("{report:?}"),
        );
    }
    println!("{{\"total\":\"values\",\"on_device\":{solved},\"different\":{different}}}");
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
    if arguments.first().is_some_and(|mode| mode == "values") {
        return values(points, number(2, 64), number(3, 365));
    }
    let cases = match arguments.first().map(String::as_str) {
        Some("functions") => programs::functions(points),
        Some("steps") => programs::steps(points),
        Some("tapes") => programs::tapes(&[0, 3, 7], points),
        _ => panic!("gate functions|steps|tapes POINTS [PART PARTS], or ode or values"),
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
