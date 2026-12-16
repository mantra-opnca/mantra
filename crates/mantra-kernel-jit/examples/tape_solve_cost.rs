//! Issue #425: whole `generic_ode` solves with the tape walked (the engine as it is), run as
//! its recorded program interpreted, and run compiled, on every `generic_ode` package of the
//! repository paired with the event documents beside it. Every result of the two back ends is
//! asserted to be the walk's, bit for bit, before anything is timed. Writes JSON to standard
//! output.
//!
//! `tape_solve_cost ROOT [--repeats N] [--subjects N]`

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::compiled::{Interpreter, ProgramBackend};
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_kernel_jit::Cranelift;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn files(directory: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(suffix))
        .collect();
    paths.sort();
    paths
}

struct Case {
    name: String,
    plan: ExecutableModelPlan,
    /// Each subject with the plan bound to its covariates.
    subjects: Vec<(SubjectEvents, ExecutableModelPlan)>,
    eta: Vec<f64>,
}

/// One pass over a case: every subject's value, predictions and first-order gradient, as bits,
/// and the seconds each of the three took.
fn pass(case: &Case) -> (Vec<u64>, [f64; 3]) {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut bits = Vec::new();
    let mut seconds = [0.0; 3];
    for (subject, bound) in &case.subjects {
        let begun = Instant::now();
        let value = mantra_engine::observation_nll_at_eta(&case.plan, subject, &case.eta, solver);
        seconds[0] += begun.elapsed().as_secs_f64();
        let begun = Instant::now();
        let rows = mantra_engine::simulate_subject(&case.plan, subject, &case.eta, solver);
        seconds[1] += begun.elapsed().as_secs_f64();
        let begun = Instant::now();
        let gradient =
            mantra_engine::observation_nll_joint_gradient(bound, subject, &case.eta, solver);
        seconds[2] += begun.elapsed().as_secs_f64();
        bits.push(value.map_or(u64::MAX, f64::to_bits));
        if let Ok(rows) = rows {
            bits.extend(rows.iter().map(|row| row.prediction.to_bits()));
        }
        if let Ok((nll, gradient)) = gradient {
            bits.push(nll.to_bits());
            bits.extend(gradient.iter().map(|entry| entry.to_bits()));
        }
    }
    (black_box(bits), seconds)
}

/// The least seconds of `repeats` passes, per operation, after one pass that makes every
/// program; and that first pass's bits.
fn timed(case: &Case, repeats: usize) -> (Vec<u64>, [f64; 3]) {
    let (bits, _) = pass(case);
    let mut least = [f64::INFINITY; 3];
    for _ in 0..repeats {
        let (again, seconds) = pass(case);
        assert_eq!(again, bits, "{}: a repeat", case.name);
        for (least, seconds) in least.iter_mut().zip(seconds) {
            *least = least.min(seconds);
        }
    }
    (bits, least)
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(arguments.get(1).expect("the repository root"));
    let option = |name: &str, default: usize| {
        arguments
            .iter()
            .position(|argument| argument == name)
            .map_or(default, |at| arguments[at + 1].parse().unwrap())
    };
    let (repeats, most_subjects) = (option("--repeats", 5), option("--subjects", 12));
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    let mut cases = Vec::new();
    for directory in directories {
        let events: Vec<Vec<SubjectEvents>> = files(&directory, ".events.json")
            .iter()
            .filter_map(|path| {
                let document = load_event_document(&std::fs::read(path).unwrap()).ok()?;
                Some(compile_event_document(&document.document).ok()?.subjects)
            })
            .collect();
        for model in files(&directory, ".model.json") {
            let Some(plan) = load_model_package(&std::fs::read(&model).unwrap())
                .ok()
                .and_then(|loaded| loaded.package.compile().ok())
            else {
                continue;
            };
            if plan.ode_tape_leaf_ids().is_none() {
                continue;
            }
            // `--only TEXT` keeps the packages whose path holds TEXT.
            if let Some(at) = arguments.iter().position(|argument| argument == "--only") {
                if !model.to_string_lossy().contains(arguments[at + 1].as_str()) {
                    continue;
                }
            }
            let eta: Vec<f64> = (0..plan.eta_ids.len())
                .map(|k| 0.2 * if k % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            // The first event document whose subjects the plan scores.
            let Some(subjects) = events.iter().find_map(|subjects| {
                let scored: Vec<_> = subjects
                    .iter()
                    .filter(|subject| {
                        mantra_engine::observation_nll_at_eta(&plan, subject, &eta, solver).is_ok()
                    })
                    .take(most_subjects)
                    .map(|subject| {
                        let bound =
                            mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                                .unwrap()
                                .unwrap_or_else(|| plan.clone());
                        (subject.clone(), bound)
                    })
                    .collect();
                (!scored.is_empty()).then_some(scored)
            }) else {
                continue;
            };
            cases.push(Case {
                name: model
                    .strip_prefix(&root)
                    .unwrap_or(&model)
                    .to_string_lossy()
                    .replace('\\', "/"),
                plan,
                subjects,
                eta,
            });
        }
    }
    let mut rows = Vec::new();
    for case in &cases {
        let (walked, walk) = timed(case, repeats);
        let mut arms = Vec::new();
        let backends: [Arc<dyn ProgramBackend>; 2] = [Arc::new(Interpreter), Arc::new(Cranelift)];
        for backend in backends {
            let name = backend.name();
            let programs = TapePrograms::new(backend);
            let begun = Instant::now();
            let (bits, seconds) = programs.run(|| timed(case, repeats));
            let whole = begun.elapsed().as_secs_f64();
            assert_eq!(bits, walked, "{}: {name}", case.name);
            let statistics = programs.statistics();
            arms.push(format!(
                "\"{name}\":{{\"seconds\":[{:.6e},{:.6e},{:.6e}],\"programs\":{},\
                 \"in_program\":{},\"walked\":{},\"whole_seconds\":{whole:.4}}}",
                seconds[0],
                seconds[1],
                seconds[2],
                statistics.programs,
                statistics.in_program,
                statistics.walked
            ));
        }
        rows.push(format!(
            "{{\"model\":\"{}\",\"affine\":{},\"tape_operations\":{},\"subjects\":{},\
             \"operations\":[\"value\",\"predictions\",\"first_order\"],\
             \"walk_seconds\":[{:.6e},{:.6e},{:.6e}],{}}}",
            case.name,
            // A component proved affine in its state is solved by a matrix exponential: its
            // tape is not walked along the solve.
            case.plan
                .generic_ode_affine_state()
                .is_some_and(|analysis| analysis.form().is_some()),
            case.plan
                .ode_tape_identity()
                .map_or(0, |identity| identity.slots()),
            case.subjects.len(),
            walk[0],
            walk[1],
            walk[2],
            arms.join(",")
        ));
    }
    println!("[{}]", rows.join(",\n"));
}
