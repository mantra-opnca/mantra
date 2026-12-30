//! The generated source of whole items (issue #480), compiled as C by this machine's compiler and
//! run as a back end of the engine's batched values, against `observation_nll_at_eta`.
#![cfg(unix)]

#[path = "../../support/closed_form_items.rs"]
mod closed_form_items;
#[allow(dead_code)]
#[path = "../support/host_c.rs"]
mod host_c;
#[path = "../support/host_values.rs"]
mod host_values;

use std::sync::Arc;

use closed_form_items::{censor_every_third, effects, plan, population, Records};
use host_values::HostValues;
use mantra_engine::value_batch::{ValueBatch, ValueLane};

fn hold(law: &'static str, two_paths: bool) {
    for censored in [false, true] {
        hold_records(law, two_paths, censored);
    }
}

fn hold_records(law: &'static str, two_paths: bool, censored: bool) {
    let records = Records {
        // The last record is a scored sample: a step left out at the end is then a difference.
        doses: 41,
        samples: 43,
        mixed: true,
        two_endpoints: law == "two endpoints",
    };
    let (plan, solver) = (plan(law, two_paths), Default::default());
    let mut subjects = population(6, records, 29);
    if censored {
        censor_every_third(&mut subjects);
    }
    let bound: Vec<_> = subjects
        .iter()
        .map(|subject| {
            mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                .unwrap()
                .unwrap_or_else(|| plan.clone())
        })
        .collect();
    let batch = ValueBatch::new(Arc::new(HostValues(law)), &plan, solver).unwrap();
    let pairs: Vec<_> = bound.iter().zip(&subjects).collect();
    let tables = batch.tables(&pairs);
    let lane = |(table, &(plan, subject)): (usize, &(_, _))| ValueLane {
        plan,
        subject,
        table,
    };
    let lanes = batch.lanes(&tables, pairs.iter().enumerate().map(lane).collect());
    let items: Vec<u32> = (0..240).map(|item| item % 6).collect();
    let effects = effects(items.len(), 3, 31);
    let (found, report) = batch.evaluate(&lanes, &items, &effects);
    assert_eq!(report.solved, items.len(), "{law}: {report:?}");
    for (item, found) in found.into_iter().enumerate() {
        let (plan, subject) = pairs[items[item] as usize];
        let eta = &effects[3 * item..3 * item + 3];
        let engine = mantra_engine::observation_nll_at_eta(plan, subject, eta, solver).unwrap();
        assert_eq!(found.unwrap().to_bits(), engine.to_bits(), "{law} {item}");
    }
}

#[test]
fn a_whole_item_in_the_generated_source_gives_the_engine_s_bits() {
    hold("additive", true);
    hold("proportional", false);
    hold("combined", false);
    hold("lognormal", false);
    hold("two endpoints", false);
}

/// A model and events of the repository, compiled, with its first six subjects: an example by
/// its name, or a fixture by `fixtures/<stem>`.
fn example(
    name: &str,
) -> (
    mantra_model::ExecutableModelPlan,
    Vec<mantra_data::SubjectEvents>,
) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (model, events) = match name.strip_prefix("fixtures/") {
        Some(_) => (format!("{name}.model.json"), format!("{name}.events.json")),
        None => (
            format!("examples/models/{name}/model.json"),
            format!("examples/models/{name}/events.json"),
        ),
    };
    let read = |file: &str| std::fs::read(root.join(file)).unwrap();
    let plan = mantra_model::load_model_package(&read(&model))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = mantra_data::load_event_document(&read(&events))
        .unwrap()
        .document;
    let events = mantra_data::compile_event_document(&events).unwrap();
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations);
    (plan.unwrap(), events.subjects.into_iter().take(6).collect())
}

/// The kernels the engine seeds an item of, in the generated source: a mammillary model's modes
/// (with a depot, and under an infusion), Michaelis-Menten elimination's Lambert W and a linear
/// system's matrix exponential, an arm per scaling power and pivot order met, each the engine's
/// own step as recorded.
#[test]
fn a_whole_item_of_every_stepped_kernel_gives_the_engine_s_bits() {
    for name in [
        "two-compartment-iv",
        "two-compartment-oral",
        "three-compartment-iv-infusion",
        "michaelis-menten-elimination",
        "fixtures/two_compartment_matrix_exponential",
        "fixtures/parent_metabolite_enterohepatic",
    ] {
        let name: &'static str = name;
        let ((plan, subjects), solver) = (example(name), Default::default());
        let bound: Vec<_> = subjects
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let batch = ValueBatch::new(
            Arc::new(HostValues(name.trim_start_matches("fixtures/"))),
            &plan,
            solver,
        )
        .unwrap();
        let pairs: Vec<_> = bound.iter().zip(&subjects).collect();
        let tables = batch.tables(&pairs);
        let lane = |(table, &(plan, subject)): (usize, &(_, _))| ValueLane {
            plan,
            subject,
            table,
        };
        let lanes = batch.lanes(&tables, pairs.iter().enumerate().map(lane).collect());
        let count = subjects.len() as u32;
        let items: Vec<u32> = (0..120).map(|item| item % count).collect();
        let width = plan.eta_ids.len();
        let effects = effects(items.len(), width, 37);
        let (found, report) = batch.evaluate(&lanes, &items, &effects);
        assert_eq!(report.solved, items.len(), "{name}: {report:?}");
        for (item, found) in found.into_iter().enumerate() {
            let (plan, subject) = pairs[items[item] as usize];
            let eta = &effects[width * item..width * (item + 1)];
            let engine = mantra_engine::observation_nll_at_eta(plan, subject, eta, solver).unwrap();
            assert_eq!(found.unwrap().to_bits(), engine.to_bits(), "{name} {item}");
        }
    }
}
