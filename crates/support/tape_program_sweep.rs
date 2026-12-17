//! The every-package sweep of `generic_ode` solves run inside a back end's tape programs
//! against the same solves outside any (issue #425), shared by `mantra-engine`'s test, which installs the
//! interpreter of recorded programs, and `mantra-kernel-jit`'s, which installs compiled ones.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::compiled::ProgramBackend;
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixture_directories() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    directories
}

fn files(directory: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(suffix))
        .collect();
    paths.sort();
    paths
}

fn plan(path: &Path) -> Option<ExecutableModelPlan> {
    load_model_package(&std::fs::read(path).unwrap())
        .ok()?
        .package
        .compile()
        .ok()
}

fn subjects(path: &Path) -> Option<Vec<SubjectEvents>> {
    let document = load_event_document(&std::fs::read(path).unwrap()).ok()?;
    Some(compile_event_document(&document.document).ok()?.subjects)
}

/// Effect vectors of dimension `q`: the origin and a moderate point.
fn etas(q: usize) -> Vec<Vec<f64>> {
    [0.0, 0.31]
        .iter()
        .map(|scale| {
            (0..q)
                .map(|k| scale * (1.0 + 0.37 * k as f64) * if k % 2 == 0 { 1.0 } else { -1.0 })
                .collect()
        })
        .collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// One subject's results at one effect vector: every number as its bits, or the error's text.
#[derive(Debug, PartialEq)]
struct Point {
    model: String,
    value: Result<u64, String>,
    predictions: Result<Vec<u64>, String>,
    first_order: Result<(u64, Vec<u64>), String>,
    second_order: Result<(u64, Vec<u64>, Vec<u64>), String>,
    /// The eta-only second-order pass the conditional-mode search reads (the fixed-width
    /// second-order carrier), every field in its `Debug` form.
    mode: String,
}

/// One solve to compare: a plan, the plan bound to the subject's covariates, the subject and an
/// effect vector.
struct Job {
    model: String,
    plan: ExecutableModelPlan,
    bound: ExecutableModelPlan,
    subject: SubjectEvents,
    eta: Vec<f64>,
}

/// Every `generic_ode` package under `fixtures/` and `validation/*/fixtures/`, paired with the
/// event documents beside it: its first subject at two effect vectors.
fn jobs() -> Vec<Job> {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut jobs = Vec::new();
    for directory in fixture_directories() {
        let events: Vec<_> = files(&directory, ".events.json")
            .iter()
            .filter_map(|path| subjects(path))
            .collect();
        for model in files(&directory, ".model.json") {
            let Some(plan) = plan(&model) else { continue };
            if plan.ode_tape_leaf_ids().is_none() {
                continue;
            }
            let q = plan.eta_ids.len();
            let mut paired = 0;
            for subject in events.iter().filter_map(|subjects| subjects.first()) {
                // A pairing the per-subject function refuses is no pairing; two are enough.
                if paired == 2
                    || mantra_engine::observation_nll_at_eta(&plan, subject, &vec![0.0; q], solver)
                        .is_err()
                {
                    continue;
                }
                paired += 1;
                let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone());
                for eta in etas(q) {
                    jobs.push(Job {
                        model: model.display().to_string(),
                        plan: plan.clone(),
                        bound: bound.clone(),
                        subject: subject.clone(),
                        eta,
                    });
                }
            }
        }
    }
    jobs
}

/// The value, the predictions, the first-order gradient and the gradient and Hessian of each
/// job, on `threads` workers of the execution layer.
fn points(jobs: &[Job], threads: usize) -> Vec<Point> {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let text = |error: mantra_types::MantraError| error.to_string();
    mantra_exec::scope(Some(threads), || {
        mantra_exec::map(mantra_exec::Axis::Subject, jobs, |job| {
            let Job {
                model,
                plan,
                bound,
                subject,
                eta,
            } = job;
            Point {
                model: model.clone(),
                value: mantra_engine::observation_nll_at_eta(plan, subject, eta, solver)
                    .map(f64::to_bits)
                    .map_err(text),
                predictions: mantra_engine::simulate_subject(plan, subject, eta, solver)
                    .map(|rows| rows.iter().map(|row| row.prediction.to_bits()).collect())
                    .map_err(text),
                first_order: mantra_engine::observation_nll_joint_gradient(
                    bound, subject, eta, solver,
                )
                .map(|(nll, gradient)| (nll.to_bits(), bits(&gradient)))
                .map_err(text),
                second_order: mantra_engine::observation_nll_joint_gradient_hessian(
                    bound, subject, eta, solver,
                )
                .map(|(nll, gradient, hessian)| {
                    (nll.to_bits(), bits(&gradient), bits(&hessian.concat()))
                })
                .map_err(text),
                mode: format!(
                    "{:?}",
                    mantra_engine::simulate_subject_with_second_order_sensitivities(
                        bound, subject, eta, solver,
                    )
                    .map_err(text)
                ),
            }
        })
    })
    .unwrap()
}

/// Runs every job outside any tape programs, inside `backend`'s on one worker, and inside a
/// second set of `backend`'s on four, and panics on the first result that differs in a bit or
/// in its error, where a set answered fewer tape evaluations than the walk did (on four
/// workers that is a context that did not reach them), or where fewer than 150 points were
/// compared.
pub fn sweep(backend: Arc<dyn ProgramBackend>) {
    let jobs = jobs();
    let walked = points(&jobs, 1);
    let scored = walked
        .iter()
        .filter(|point| point.first_order.is_ok())
        .count();
    // A sweep that compared the walk with itself would pass every comparison below.
    assert!(scored >= 150, "{scored} points with a gradient");
    for threads in [1, 4] {
        let programs = TapePrograms::new(backend.clone());
        let programmed = programs.run(|| points(&jobs, threads));
        let statistics = programs.statistics();
        assert_eq!(walked.len(), programmed.len());
        for (walked, programmed) in walked.iter().zip(&programmed) {
            assert_eq!(walked, programmed, "{} on {threads} workers", walked.model);
        }
        eprintln!(
            "{threads} workers: {} points, {scored} with a gradient; {} programs, {} tape \
evaluations in a program ({} second order), {} walked",
            walked.len(),
            statistics.programs,
            statistics.in_program,
            statistics.second_order_in_program,
            statistics.walked
        );
        // The second-order closures' programs ran: the mode pass is a fixed-width solve.
        assert!(
            statistics.second_order_in_program >= 100_000,
            "{} second-order evaluations in a program",
            statistics.second_order_in_program
        );
        // Packages that hold one tape share its programs, so there are fewer programs than
        // packages; two workers that meet one branch together may each make it.
        assert!(
            statistics.programs >= 40,
            "{} programs",
            statistics.programs
        );
        assert!(
            statistics.in_program >= 400_000,
            "{} in a program",
            statistics.in_program
        );
        assert!(
            statistics.in_program > statistics.walked,
            "{} in a program, {} walked",
            statistics.in_program,
            statistics.walked
        );
    }
    // Outside a set of programs nothing is made: a set that ran nothing has done nothing,
    // though the solves above ran while it existed.
    let idle = TapePrograms::new(backend);
    let _ = points(&jobs[..jobs.len().min(8)], 1);
    assert_eq!(idle.statistics(), Default::default());
}
