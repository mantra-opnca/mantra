//! The every-package sweep of kernel programs against the per-subject functions (issue #425),
//! shared by `mantra-engine`'s test, which steps through recorded programs interpreted, and
//! `mantra-kernel-jit`'s, which steps through compiled ones.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::compiled::CompiledSteps;
use mantra_engine::kernel_program::{
    FirstOrderProgram, SecondOrderProgram, SubjectModeSensitivities, ValueProgram,
};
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

/// Effect vectors of dimension `q`: the origin, a moderate point and a far one.
fn etas(q: usize) -> Vec<Vec<f64>> {
    [0.0, 0.31, -1.7]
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

#[derive(Default)]
struct Tally {
    refused: BTreeMap<String, usize>,
    in_program: usize,
    fell_back: usize,
    plans: usize,
}

impl Tally {
    fn refuse(&mut self, refusal: impl ToString) {
        *self.refused.entry(refusal.to_string()).or_default() += 1;
    }

    fn count(&mut self, in_program: bool) {
        if in_program {
            self.in_program += 1;
        } else {
            self.fell_back += 1;
        }
    }
}

/// Every package under `fixtures/` and `validation/*/fixtures/`, paired with every event
/// document beside it, at three effect vectors: each program against its per-subject function,
/// bit for bit and error for error, its one-compartment steps through `steps` where given.
/// Panics on the first difference, and where fewer than 300 points of an operation ran in a
/// program.
pub fn sweep(steps: Option<&CompiledSteps<'_>>) {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let (mut value, mut first, mut second, mut simulation, mut mode, mut sensitivity) = (
        Tally::default(),
        Tally::default(),
        Tally::default(),
        Tally::default(),
        Tally::default(),
        Tally::default(),
    );
    for directory in fixture_directories() {
        let events: Vec<_> = files(&directory, ".events.json")
            .iter()
            .filter_map(|path| subjects(path))
            .collect();
        for model in files(&directory, ".model.json") {
            let Some(plan) = plan(&model) else { continue };
            let q = plan.eta_ids.len();
            let value_program = ValueProgram::new(&plan, solver).map(|program| match steps {
                Some(steps) => program.with_compiled_steps(steps),
                None => program,
            });
            match &value_program {
                Ok(_) => value.plans += 1,
                Err(refusal) => value.refuse(refusal),
            }
            for subject in events.iter().flat_map(|subjects| subjects.iter().take(2)) {
                // A pairing the per-subject function refuses is no pairing.
                if mantra_engine::observation_nll_at_eta(&plan, subject, &vec![0.0; q], solver)
                    .is_err()
                {
                    continue;
                }
                if let Ok(program) = &value_program {
                    match program.subject(subject) {
                        Err(refusal) => value.refuse(refusal),
                        Ok(mut subject_program) => {
                            for eta in etas(q) {
                                let pass =
                                    program.observation_nll(&mut subject_program, subject, &eta);
                                let engine = mantra_engine::observation_nll_at_eta(
                                    &plan, subject, &eta, solver,
                                );
                                assert_eq!(
                                    pass.result.as_ref().ok().map(|nll| nll.to_bits()),
                                    engine.as_ref().ok().map(|nll| nll.to_bits()),
                                    "{model:?} value"
                                );
                                assert_eq!(pass.result.is_err(), engine.is_err());
                                value.count(pass.in_program);

                                let mut predictions = Vec::new();
                                let pass = program.simulate(
                                    &mut subject_program,
                                    subject,
                                    &eta,
                                    &mut predictions,
                                );
                                let engine =
                                    mantra_engine::simulate_subject(&plan, subject, &eta, solver);
                                assert_eq!(pass.result.is_err(), engine.is_err());
                                if let Ok(rows) = engine {
                                    let engine_predictions: Vec<f64> =
                                        rows.iter().map(|row| row.prediction).collect();
                                    assert_eq!(
                                        bits(&predictions),
                                        bits(&engine_predictions),
                                        "{model:?} simulation"
                                    );
                                    if pass.in_program {
                                        // The rows a caller reads identities from are the
                                        // per-subject function's rows.
                                        assert_eq!(subject_program.rows(), &rows[..]);
                                    }
                                }
                                simulation.count(pass.in_program);
                            }
                        }
                    }
                }

                // The first-order function takes a plan bound to the subject's covariates.
                let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone());
                // The joint first-order sensitivities an expected-information metric reads.
                let mut any_in_program = false;
                for eta in etas(q) {
                    let pass = mantra_engine::kernel_program::sensitivities_pass(
                        &bound, subject, &eta, solver,
                    );
                    let engine = mantra_engine::simulate_subject_with_sensitivities(
                        &bound, subject, &eta, solver,
                    );
                    assert_eq!(
                        format!("{:?}", pass.result.as_ref().map_err(ToString::to_string)),
                        format!("{:?}", engine.as_ref().map_err(ToString::to_string)),
                        "{model:?} sensitivities"
                    );
                    sensitivity.count(pass.in_program);
                    any_in_program |= pass.in_program;
                }
                if any_in_program {
                    sensitivity.plans += 1;
                }

                // The conditional-mode search's second-order eta pass, on the plan the
                // per-subject function takes (bound).
                let mut sensitivities = SubjectModeSensitivities::new(&bound, subject, solver);
                if sensitivities.in_program() {
                    mode.plans += 1;
                }
                for eta in etas(q) {
                    let before = sensitivities.passes_in_program();
                    let pass = sensitivities.at(&eta);
                    let engine = mantra_engine::simulate_subject_with_second_order_sensitivities(
                        &bound, subject, &eta, solver,
                    );
                    // Debug forms: every field, a `-0.0` and a NaN told apart.
                    assert_eq!(
                        format!("{:?}", pass.as_ref().map_err(ToString::to_string)),
                        format!("{:?}", engine.as_ref().map_err(ToString::to_string)),
                        "{model:?} mode sensitivities"
                    );
                    mode.count(sensitivities.passes_in_program() > before);
                }

                let second_order =
                    SecondOrderProgram::new(&bound, q, solver).map(|program| match steps {
                        Some(steps) => program.with_compiled_steps(steps),
                        None => program,
                    });
                match second_order {
                    Err(refusal) => second.refuse(refusal),
                    Ok(program) => match program.subject(subject) {
                        Err(refusal) => second.refuse(refusal),
                        Ok(mut subject_program) => {
                            second.plans += 1;
                            for eta in etas(q) {
                                let pass = program.observation_nll_joint_gradient_hessian(
                                    &mut subject_program,
                                    subject,
                                    &eta,
                                );
                                let engine = mantra_engine::observation_nll_joint_gradient_hessian(
                                    &bound, subject, &eta, solver,
                                );
                                assert_eq!(pass.result.is_err(), engine.is_err(), "{model:?}");
                                if let (Ok(program), Ok(engine)) = (&pass.result, &engine) {
                                    assert_eq!(
                                        program.0.to_bits(),
                                        engine.0.to_bits(),
                                        "{model:?} second order"
                                    );
                                    assert_eq!(bits(&program.1), bits(&engine.1), "{model:?}");
                                    assert_eq!(
                                        bits(&program.2.concat()),
                                        bits(&engine.2.concat()),
                                        "{model:?} Hessian"
                                    );
                                }
                                second.count(pass.in_program);
                            }
                        }
                    },
                }
                let program = match FirstOrderProgram::new(&bound, q, solver) {
                    Ok(program) => match steps {
                        Some(steps) => program.with_compiled_steps(steps),
                        None => program,
                    },
                    Err(refusal) => {
                        first.refuse(refusal);
                        continue;
                    }
                };
                first.plans += 1;
                let mut subject_program = match program.subject(subject) {
                    Ok(subject_program) => subject_program,
                    Err(refusal) => {
                        first.refuse(refusal);
                        continue;
                    }
                };
                for eta in etas(q) {
                    let pass =
                        program.observation_nll_joint_gradient(&mut subject_program, subject, &eta);
                    let engine = mantra_engine::observation_nll_joint_gradient(
                        &bound, subject, &eta, solver,
                    );
                    assert_eq!(pass.result.is_err(), engine.is_err(), "{model:?}");
                    if let (Ok((nll, gradient)), Ok((engine_nll, engine_gradient))) =
                        (&pass.result, &engine)
                    {
                        assert_eq!(nll.to_bits(), engine_nll.to_bits(), "{model:?} first order");
                        assert_eq!(bits(gradient), bits(engine_gradient), "{model:?} gradient");
                    }
                    first.count(pass.in_program);
                }
            }
        }
    }
    for (name, tally) in [
        ("value", &value),
        ("first order", &first),
        ("second order", &second),
        ("simulation", &simulation),
        ("mode sensitivities", &mode),
        ("first-order sensitivities", &sensitivity),
    ] {
        eprintln!(
            "{name}: {} plans, {} points in a program, {} through the per-subject function; \
refused: {:?}",
            tally.plans, tally.in_program, tally.fell_back, tally.refused
        );
    }
    // A sweep in which everything was refused or fell back would pass every comparison above.
    assert!(value.in_program >= 300, "{}", value.in_program);
    assert!(simulation.in_program >= 300, "{}", simulation.in_program);
    assert!(first.in_program >= 300, "{}", first.in_program);
    assert!(second.in_program >= 300, "{}", second.in_program);
    assert!(mode.in_program >= 300, "{}", mode.in_program);
    assert!(sensitivity.in_program >= 300, "{}", sensitivity.in_program);
}
