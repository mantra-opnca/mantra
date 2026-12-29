//! Gate 1 of the device work (issue #425): recorded programs on a CUDA device against the
//! interpreter, bit for bit.
//!
//! `gate ode SUBJECTS DRAWS` runs the example library's batched `generic_ode` items on the device
//! against the engine's own, and times both; `ode-eta` and `ode-joint` run second-order passes, over
//! the random effects and over the fixed parameters with them; `gradient` runs the checkpointed
//! adjoint (issue #484). Each takes a stepper after `DRAWS` (`tsit45_jet` or `vern7_jet`) and runs
//! both without one. A case is printed as it ends, so a run that is stopped says what it covered.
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
#[path = "../support/gradient_items.rs"]
mod gradient_items;
#[path = "../support/ode_items.rs"]
mod ode_items;
#[path = "../support/programs.rs"]
mod programs;
#[path = "../support/wide_network.rs"]
mod wide_network;

use std::sync::{Arc, Mutex};
use std::time::Instant;

use mantra_engine::ode_batch::OdeBatchBackend;
use mantra_exec::split::Split;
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

/// The steppers asked for: `of`, or both.
fn steppers(of: Option<&String>) -> Vec<(&'static str, GenericOdeSolverMethod)> {
    let mut all = vec![
        ("tsit45_jet", GenericOdeSolverMethod::Tsit45Jet),
        ("vern7_jet", GenericOdeSolverMethod::Vern7Jet),
    ];
    all.retain(|(name, _)| of.is_none_or(|of| of == name));
    assert!(!all.is_empty(), "a stepper is tsit45_jet or vern7_jet");
    all
}

fn ode(pass: ode_items::Pass, subjects: usize, draws: usize, stepper: Option<&String>) {
    let solver = Arc::new(DeviceOdeSolver::new(open()));
    let (mut solved, mut different) = (0, 0);
    for (pair, method) in steppers(stepper) {
        ode_items::outcomes(solver.clone(), method, pass, subjects, draws, |outcome| {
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
        });
    }
    println!("{{\"total\":\"ode\",\"on_device\":{solved},\"different\":{different}}}");
    if different > 0 || solved == 0 {
        std::process::exit(1);
    }
}

/// The seconds of each part of a split, and its counts.
fn parts(split: &Split) -> String {
    let part = |part: &mantra_exec::split::Part| match part.count {
        0 => format!("{} {:.6} s", part.name, part.seconds),
        count => format!("{} {count}", part.name),
    };
    let parts: Vec<_> = split.parts().iter().map(part).collect();
    parts.join(", ")
}

/// The fastest of `runs` runs of `work` in seconds, and what the last gave.
fn best<T>(runs: usize, mut work: impl FnMut() -> T) -> (f64, T) {
    let mut fastest = f64::INFINITY;
    let mut last = None;
    for _ in 0..runs {
        let started = Instant::now();
        last = Some(work());
        fastest = fastest.min(started.elapsed().as_secs_f64());
    }
    (fastest, last.expect("a run"))
}

fn values(subjects: usize, draws: usize, doses: usize) {
    use mantra_data::EventKind;
    use mantra_engine::kernel_program::compiled::CompiledSteps;
    use mantra_engine::kernel_program::{SubjectValue, ValueProgram};
    use mantra_engine::value_batch::{ValueBatch, ValueLane};
    let device = Arc::new(open());
    let solver = Default::default();
    let (mut solved, mut different) = (0, 0);
    for (law, mixed, spoiled, censored) in [
        ("combined", false, false, false),
        ("additive", true, false, false),
        ("proportional", true, false, false),
        ("combined", true, false, false),
        ("lognormal", true, false, false),
        ("two endpoints", true, false, false),
        ("combined", true, true, false),
        ("additive", true, false, true),
        ("proportional", true, false, true),
        ("combined", true, false, true),
        ("lognormal", true, false, true),
        ("two endpoints", true, false, true),
    ] {
        let records = closed_form_items::Records {
            doses,
            samples: 24,
            mixed,
            two_endpoints: law == "two endpoints",
        };
        let mut population = closed_form_items::population(subjects, records, 17);
        if censored {
            closed_form_items::censor_every_third(&mut population);
        }
        let plan = closed_form_items::plan(law, law == "additive");
        let count = subjects * draws;
        let width = plan.eta_ids.len();
        let mut effects = closed_form_items::effects(count, width, 23);
        if spoiled {
            // A subject the engine refuses, and an item whose clearance is not finite.
            let mut events = population[0].events.iter_mut();
            let scored = events.find(|e| matches!(e.event, EventKind::Observation { .. }));
            scored.expect("a scored record").event = EventKind::right_censored(0.1);
            effects[(count - 1) * width] = 1.0e4;
        }
        let bound: Vec<_> = population
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let backend = Arc::new(mantra_kernel_cuda::value_device::DeviceValues::new(
            Arc::clone(&device),
        ));
        let started = Instant::now();
        let batch = ValueBatch::new(Arc::clone(&backend) as _, &plan, solver)
            .unwrap_or_else(|refusal| panic!("{law}: {refusal}"));
        let pairs: Vec<_> = bound.iter().zip(&population).collect();
        let tables = batch.tables(&pairs);
        let tables_in = started.elapsed().as_secs_f64();
        let (lanes_in, lanes) = best(3, || {
            let lane = |(table, &(plan, subject)): (usize, &(_, _))| ValueLane {
                plan,
                subject,
                table,
            };
            batch.lanes(&tables, pairs.iter().enumerate().map(lane).collect())
        });
        let items: Vec<u32> = (0..count).map(|item| (item / draws) as u32).collect();
        // The first batch compiles the kernel and uploads the records.
        let first_split = Split::new();
        let (first_in, (first, _)) =
            first_split.run(|| best(1, || batch.evaluate(&lanes, &items, &effects)));
        let (warm_in, (again, report)) = best(5, || batch.evaluate(&lanes, &items, &effects));
        // One more, whose parts wait for the device, so that the timed ones do not.
        let warm_split = Split::new();
        warm_split.run(|| batch.evaluate(&lanes, &items, &effects));
        // A sampler's proposal step: one item a subject, a batch at a time.
        let small: Vec<u32> = (0..subjects as u32).collect();
        let one_each: Vec<f64> = (0..subjects)
            .flat_map(|s| effects[s * draws * width..][..width].to_vec())
            .collect();
        let (small_in, _) = best(50, || batch.evaluate(&lanes, &small, &one_each));

        let of_subject: Vec<usize> = (0..subjects).collect();
        // One program per subject on every thread, built once and evaluated many times. Building is
        // timed apart, as the device arm's tables are.
        let eta = |item: usize| &effects[item * width..(item + 1) * width];
        let (engine_setup_in, programs) = best(3, || {
            mantra_exec::map(mantra_exec::Axis::Subject, &of_subject, |&s| {
                Mutex::new(SubjectValue::of_bound_plan(
                    &bound[s],
                    &population[s],
                    solver,
                ))
            })
        });
        let (engine_in, engine) = best(5, || {
            mantra_exec::map(mantra_exec::Axis::Subject, &of_subject, |&s| {
                let mut value = programs[s].lock().expect("a subject's program");
                (s * draws..(s + 1) * draws)
                    .map(|i| value.observation_nll(eta(i)).unwrap_or(f64::NAN))
                    .collect::<Vec<_>>()
            })
            .concat()
        });
        // The same programs with their steps compiled.
        let steps = CompiledSteps::new(&mantra_kernel_jit::Cranelift);
        let (compiled_setup_in, programs) = best(3, || {
            mantra_exec::map(mantra_exec::Axis::Subject, &of_subject, |&s| {
                let program = ValueProgram::new(&bound[s], solver)
                    .expect("a program")
                    .with_compiled_steps(&steps);
                let held = program
                    .subject_of_bound_plan(&population[s])
                    .expect("a subject's program");
                Mutex::new((program, held))
            })
        });
        let (compiled_in, compiled) = best(5, || {
            mantra_exec::map(mantra_exec::Axis::Subject, &of_subject, |&s| {
                let mut program = programs[s].lock().expect("a subject's program");
                let (program, held) = &mut *program;
                (s * draws..(s + 1) * draws)
                    .map(|i| {
                        let found = program.observation_nll(held, &population[s], eta(i));
                        found.result.unwrap_or(f64::NAN)
                    })
                    .collect::<Vec<_>>()
            })
            .concat()
        });
        let bits = |found: &mantra_types::Result<f64>| {
            found
                .as_ref()
                .map_or(f64::NAN.to_bits(), |value| value.to_bits())
        };
        let unlike = (0..count)
            .filter(|&i| {
                let expected = engine[i].to_bits();
                bits(&first[i]) != expected
                    || bits(&again[i]) != expected
                    || compiled[i].to_bits() != expected
            })
            .count();
        if spoiled {
            assert_eq!(report.solved, count - draws - 1, "{report:?}");
        }
        different += unlike;
        solved += report.solved;
        let line = serde_json::json!({
            "case": format!("{law}{}{}", if mixed { " mixed" } else { "" },
                if spoiled { " spoiled" } else if censored { " censored" } else { "" }),
            "subjects": subjects, "draws": draws, "items": count, "steps": tables.steps.len(),
            "on_device": report.solved, "on_engine": report.engine, "different": unlike,
            "tables_seconds": tables_in, "lanes_seconds": lanes_in, "first_seconds": first_in,
            "first_phases": parts(&first_split), "warm_seconds": warm_in,
            "warm_phases": parts(&warm_split),
            "warm_microseconds_per_item": warm_in / count as f64 * 1.0e6,
            "one_item_a_subject_seconds": small_in, "engine_seconds": engine_in,
            "engine_setup_seconds": engine_setup_in, "compiled_seconds": compiled_in,
            "compiled_setup_seconds": compiled_setup_in,
            "steps_compiled": format!("{:?}", steps.statistics()),
        });
        println!("{line}");
    }
    println!("{{\"total\":\"values\",\"on_device\":{solved},\"different\":{different}}}");
    if different > 0 || solved == 0 {
        std::process::exit(1);
    }
}

fn gradient(subjects: usize, draws: usize, stepper: Option<&String>) {
    let solver: Arc<dyn OdeBatchBackend> = Arc::new(DeviceOdeSolver::new(open()));
    let (mut solved, mut different) = (0, 0);
    for (pair, method) in steppers(stepper) {
        gradient_items::outcomes(&solver, method, subjects, draws, |of| {
            different += of.different;
            solved += of.solved;
            println!(
                "{{\"case\":{:?},\"pair\":{pair:?},\"items\":{},\"on_device\":{},\"different\":{},\"first_seconds\":{:.4},\"again_seconds\":{:.4},\"engine_seconds\":{:.4},\"report\":{:?}}}",
                of.package, of.items, of.solved, of.different, of.first, of.again, of.engine, of.report,
            );
        });
    }
    println!("{{\"total\":\"gradient\",\"on_device\":{solved},\"different\":{different}}}");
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
    let points = number(1, 1000);
    if arguments.first().is_some_and(|of| of == "gradient") {
        return gradient(points, number(2, 64), arguments.get(3));
    }
    let pass = match arguments.first().map(String::as_str) {
        Some("ode") => Some(ode_items::Pass::Value),
        Some("ode-eta") => Some(ode_items::Pass::Eta),
        Some("ode-joint") => Some(ode_items::Pass::Joint),
        _ => None,
    };
    if let Some(pass) = pass {
        return ode(pass, points, number(2, 64), arguments.get(3));
    }
    if arguments.first().is_some_and(|mode| mode == "values") {
        return values(points, number(2, 64), number(3, 365));
    }
    let cases = match arguments.first().map(String::as_str) {
        Some("functions") => programs::functions(points),
        Some("steps") => programs::steps(points),
        Some("tapes") => programs::tapes(&[0, 3, 7], points),
        _ => panic!("gate functions|steps|tapes POINTS [PART PARTS], or ode, gradient or values"),
    };
    let (part, parts) = (number(2, 0), number(3, 1));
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
