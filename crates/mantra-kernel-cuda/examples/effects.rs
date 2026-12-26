//! Times the contracted adjoint's prototype on a CUDA device against the engine on every thread
//! (issue #480), then the mode search's passes and whole searches of as many subjects, one JSON line
//! each, and exits 1 where a bit differs or the device did nothing. The engine runs its compiled steps
//! and tapes, as the `mantra` binary does. EVENTS must hold as many subjects as the most lanes.
//!
//! `effects MODEL EVENTS LANES[,LANES...] [--threads N] [--runs N] [--forward N] [--back N]
//! [--capacity N] [--gib N] [--keep-stages]`

#[path = "../support/effects_items.rs"]
mod effects_items;
#[path = "../support/search_passes.rs"]
mod search_passes;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use effects_items::{bits, directions, solver, Items};
use mantra_engine::contracted_adjoint::batch::effects::EffectsAdjoint;
use mantra_engine::kernel_program::{
    higher_order_steps, higher_order_tapes, tape_program::TapePrograms,
};
use mantra_exec::Axis;
use mantra_kernel_cuda::device::{Device, DeviceOdeSolver};
use mantra_kernel_cuda::effects_device::{DeviceEffects, Settings};
use mantra_kernel_jit::Cranelift;
use mantra_model::GenericOdeSolverMethod;
use search_passes::Searches;

fn main() {
    higher_order_steps::install(Arc::new(Cranelift));
    higher_order_tapes::install(Arc::new(Cranelift));
    TapePrograms::new(Arc::new(Cranelift)).run(time);
}

fn time() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str, otherwise: usize| {
        arguments
            .iter()
            .position(|argument| argument == name)
            .map_or(otherwise, |at| arguments[at + 1].parse().expect("a count"))
    };
    let threads = match option("--threads", 0) {
        0 => None,
        threads => Some(threads),
    };
    let runs = option("--runs", 3).max(1);
    let settings = Settings {
        keep_stages: arguments.iter().any(|argument| argument == "--keep-stages"),
        forward: option("--forward", 64) as i32,
        back: option("--back", 32) as i32,
        numbers: option("--gib", 4) << 27,
        capacity: option("--capacity", 1024),
    };
    let open = || {
        Device::open().unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        })
    };
    let device = DeviceEffects::new(open(), settings);
    let searches = Searches {
        backend: Arc::new(DeviceOdeSolver::new(open())),
        solver: solver(GenericOdeSolverMethod::Tsit45Jet),
        threads,
        runs,
    };
    let mut failed = false;
    for lanes in arguments[2].split(',') {
        let lanes: usize = lanes.parse().expect("a count of lanes");
        let ran = mantra_exec::scope(threads, || {
            let (model, events) = (Path::new(&arguments[0]), Path::new(&arguments[1]));
            let held = Items::read(model, events, lanes);
            let items = held.items();
            let adjoint =
                EffectsAdjoint::new(&held.plan, solver(GenericOdeSolverMethod::Tsit45Jet)).unwrap();
            let indices: Vec<usize> = (0..items.len()).collect();
            let (mut engine, mut expected) = (Vec::new(), Vec::new());
            for _ in 0..runs {
                let clock = Instant::now();
                expected = mantra_exec::map(Axis::Point, &indices, |&at| {
                    adjoint.by_engine(items[at], at, &directions)
                });
                engine.push(clock.elapsed().as_secs_f64());
            }
            // The first run compiles the kernel and finds the room for the steps.
            let (mut on_device, mut different, mut solved) = (Vec::new(), 0, usize::MAX);
            let (mut phases, mut reports) = (Vec::new(), Vec::new());
            for _ in 0..=runs {
                let clock = Instant::now();
                let (found, report) = adjoint.evaluate(&device, &items, &directions);
                on_device.push(clock.elapsed().as_secs_f64());
                phases.push(format!("{:?}", device.phases()));
                let same = |at: &usize| bits(&found[*at]) == bits(&expected[*at]);
                different += indices.iter().filter(|at| !same(at)).count();
                solved = solved.min(report.solved);
                reports.push(format!("{report:?}"));
            }
            let least = |of: &[f64]| of.iter().copied().fold(f64::INFINITY, f64::min);
            println!(
                "{}",
                serde_json::json!({
                    "device": device.name(), "lanes": lanes, "threads": mantra_exec::current_threads(),
                    "settings": format!("{settings:?}"), "on_device": solved, "different": different,
                    "engine_seconds": engine, "cold_seconds": on_device[0], "warm_seconds": &on_device[1..],
                    "gain_warm": least(&engine) / least(&on_device[1..]),
                    "phases": phases, "reports": reports,
                })
            );
            let searched = searches.time(&held.plan, &held.population(lanes));
            different > 0 || solved == 0 || !searched
        });
        failed |= ran.expect("the threads");
    }
    if failed {
        std::process::exit(1);
    }
}
