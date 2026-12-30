//! The batched gradient over the example library's `generic_ode` packages with their own events and
//! two hybrid networks, against the engine's checkpointed adjoint to the bit (issue #484). Shared by
//! the host's test and the device's gate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use mantra_engine::contracted_adjoint::batch::GradientBatch;
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_engine::ode_batch::OdeBatchBackend;
use mantra_exec::Axis;
use mantra_model::{load_model_package, GenericOdeSolverMethod, GenericOdeSolverPolicy};

use crate::wide_network::wide_network;

pub const WIDE: &str = "two hidden layers of 32";

fn latent(width: usize, item: usize) -> Vec<f64> {
    (0..width)
        .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
        .collect()
}

/// One package's batch: its items, those the back end solved and scored, those whose answer is not the
/// engine's to the bit, and the seconds of the first run, of a second and of the engine.
#[allow(dead_code)] // The test reads no clock.
pub struct Outcome {
    pub package: String,
    pub items: usize,
    pub solved: usize,
    pub scored: usize,
    pub different: usize,
    pub first: f64,
    pub again: f64,
    pub engine: f64,
    pub report: String,
}

/// Every package's gradients on `method` at `draws` latent vectors for each of up to `subjects`
/// subjects, and one more so far out that the engine has to say why it fails.
/// `each` is told of a package when it ends.
pub fn outcomes(
    backend: &Arc<dyn OdeBatchBackend>,
    method: GenericOdeSolverMethod,
    subjects: usize,
    draws: usize,
    mut each: impl FnMut(&Outcome),
) -> Vec<Outcome> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut sources: Vec<(PathBuf, PathBuf)> = std::fs::read_dir(root.join("examples/models"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| (path.join("model.json"), path.join("events.json")))
        .filter(|(_, events)| events.is_file())
        .collect();
    sources.sort();
    let hybrid = |kind: &str| root.join(format!("fixtures/neural_hybrid_ode.{kind}.json"));
    sources.push((hybrid("model"), hybrid("events")));
    let mut sources: Vec<_> = sources
        .into_iter()
        .filter_map(|(model, events)| {
            let name = model.strip_prefix(&root).unwrap().display().to_string();
            Some((name, std::fs::read(&model).ok()?, events))
        })
        .collect();
    sources.push((WIDE.into(), wide_network(32), hybrid("events")));
    let solver = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        ..Default::default()
    };
    let mut held = Vec::new();
    for (name, package, events) in sources {
        let Some(plan) = load_model_package(&package)
            .ok()
            .and_then(|loaded| loaded.package.compile().ok())
            .filter(|plan| plan.ode_tape_leaf_ids().is_some())
        else {
            continue;
        };
        let mut events: serde_json::Value =
            serde_json::from_slice(&std::fs::read(events).unwrap()).unwrap();
        if name.contains("friberg") {
            // The declared start is restored while the model runs, and a record is missing.
            let records = events["records"].as_array_mut().unwrap();
            let at = |time: f64| move |record: &serde_json::Value| record["time"] == time;
            let reset = records.iter().position(at(240.0)).unwrap();
            let subject = records[reset]["subject"].clone();
            let missing = &mut records[reset - 1];
            missing["kind"] = "missing_observation".into();
            missing.as_object_mut().unwrap().remove("value");
            let row = records.len();
            records.insert(
                reset,
                serde_json::json!({"subject": subject, "time": 200.0, "order": null,
                    "source_row": row, "kind": "reset"}),
            );
        }
        let events = serde_json::to_vec(&events).unwrap();
        let events = mantra_data::load_event_document(&events).unwrap().document;
        let events = mantra_data::compile_event_document(&events).unwrap();
        let plan =
            mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations)
                .unwrap();
        let batch = match GradientBatch::new(backend.clone(), &plan, solver) {
            Ok(batch) => batch,
            Err(why) => {
                println!("{name}: refused, {why}");
                continue;
            }
        };
        let engine = ExplicitAdjoint::new(&plan, solver).unwrap();
        let chosen: Vec<_> = events.subjects.iter().take(subjects).collect();
        let bound: Vec<_> = chosen
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let mut etas: Vec<_> = (0..chosen.len() * draws)
            .map(|item| latent(plan.eta_ids.len(), item))
            .collect();
        // Far from any effect: a solve or a likelihood fails, and the engine says why.
        etas.push(vec![200.0; plan.eta_ids.len()]);
        let items: Vec<_> = etas
            .iter()
            .enumerate()
            .map(|(item, eta)| {
                let subject = item % chosen.len();
                (&bound[subject], chosen[subject], eta.as_slice())
            })
            .collect();
        let clock = Instant::now();
        let expected = mantra_exec::map(Axis::Point, &items, |(plan, subject, eta)| {
            engine.observation_gradient(plan, subject, eta, solver)
        });
        let engine = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let (found, report) = batch.evaluate(&items);
        let first = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let (twice, _) = batch.evaluate(&items);
        let again = clock.elapsed().as_secs_f64();
        let bits = |of: &mantra_types::Result<(f64, Vec<f64>)>| match of {
            Ok((value, gradient)) => Ok(std::iter::once(value)
                .chain(gradient)
                .map(|number| number.to_bits())
                .collect::<Vec<u64>>()),
            Err(why) => Err(why.to_string()),
        };
        let same = |item: &usize| {
            let expected = bits(&expected[*item]);
            bits(&found[*item]) == expected && bits(&twice[*item]) == expected
        };
        let outcome = Outcome {
            package: name,
            items: items.len(),
            solved: report.solved,
            scored: report.scored,
            different: (0..items.len()).filter(|item| !same(item)).count(),
            first,
            again,
            engine,
            report: format!("{report:?}"),
        };
        each(&outcome);
        held.push(outcome);
    }
    held
}
