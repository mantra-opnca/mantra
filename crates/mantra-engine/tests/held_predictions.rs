//! A subject's predictions held while the residual parameters move
//! ([`mantra_engine::residual_term::HeldPredictions`], issue #480) score as
//! [`mantra_engine::observation_nll_at_eta`] does there, bit for bit, over the example library.

use std::path::Path;

use mantra_engine::residual_term::{HeldPredictions, ResidualTerm};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};

fn example(name: &str) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let read = |file: &str| std::fs::read(directory.join(name).join(file)).unwrap();
    let package = mantra_model::load_model_package(&read("model.json")).unwrap();
    let plan = package.package.compile().unwrap();
    let events = mantra_data::load_event_document(&read("events.json")).unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    let declared = &population.declarations;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, declared).unwrap();
    (plan, population)
}

#[test]
fn held_predictions_score_as_the_subject_solved_again() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let mut names: Vec<String> = (std::fs::read_dir(directory).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    let solver = GenericOdeSolverPolicy::default();
    let (mut held_plans, mut others, mut scored, mut unscored) = (0, 0, 0, 0);
    for name in names {
        let (plan, population) = example(&name);
        let at = plan.free_residual_log_coordinates();
        if at.is_empty() || !ResidualTerm::reads_predictions_alone(&plan) {
            others += 1;
            continue;
        }
        let mut any = false;
        for subject in population.subjects.iter().take(2) {
            for effect in [0.0, 0.3] {
                let eta = vec![effect; plan.eta_dimension()];
                let bind = |plan: &ExecutableModelPlan| {
                    mantra_engine::covariates::bind_subject_covariates(plan, subject)
                        .unwrap()
                        .unwrap_or_else(|| plan.clone())
                };
                let Some(held) = HeldPredictions::at(&bind(&plan), subject, &eta, solver) else {
                    continue;
                };
                any = true;
                let mut values = Vec::new();
                // The last two are far enough that a variance underflows or a term overflows.
                for shift in [0.0, 0.4, -1.1, -400.0, 800.0] {
                    let moved: Vec<f64> = at.iter().map(|value| value + shift).collect();
                    let Ok(moved) = plan.with_free_residual_log_coordinates(&moved) else {
                        continue;
                    };
                    let moved = bind(&moved);
                    let solved =
                        mantra_engine::observation_nll_at_eta(&moved, subject, &eta, solver);
                    match held.observation_nll(&moved, &eta) {
                        Some(value) => {
                            let solved = solved.unwrap();
                            assert_eq!(value.to_bits(), solved.to_bits(), "{name}: {shift}");
                            values.push(value.to_bits());
                            scored += 1;
                        }
                        // Refused, or scored another way: the caller asks the function itself.
                        None => {
                            assert!(shift.abs() > 100.0, "{name}: {shift} not scored");
                            unscored += 1;
                        }
                    }
                }
                values.dedup();
                assert!(
                    values.len() > 1,
                    "{name}: the residual parameters moved no term"
                );
            }
        }
        held_plans += usize::from(any);
    }
    println!("{held_plans} plans held, {others} not, {scored} terms scored, {unscored} not");
    assert!(
        held_plans > 20 && others > 0,
        "{held_plans} held, {others} not"
    );
    assert!(
        scored > 200 && unscored > 0,
        "{scored} scored, {unscored} not"
    );
}
