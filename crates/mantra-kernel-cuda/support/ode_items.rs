//! Batched `generic_ode` items for a back end: the example library's packages with their own
//! events, a few latent vectors each, held to the bits of the engine's own passes.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use mantra_data::SubjectEvents;
use mantra_engine::ode_batch::{OdeBatch, OdeBatchBackend, OdeBatchOrder, OdeBatchReport};
use mantra_exec::Axis;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};

/// What an item computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    Value,
    /// Value, gradient and Hessian over the random effects.
    Eta,
    /// Those over the fixed parameters and the random effects.
    Joint,
}

impl Pass {
    fn order(self, plan: &ExecutableModelPlan) -> OdeBatchOrder {
        match self {
            Self::Value => OdeBatchOrder::Value,
            Self::Eta => OdeBatchOrder::over_eta(plan),
            Self::Joint => OdeBatchOrder::joint(plan),
        }
    }

    /// Every number the pass gives, by its bits.
    fn run(
        self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
    ) -> mantra_types::Result<Vec<u64>> {
        let numbers = match self {
            Self::Value => {
                vec![mantra_engine::observation_nll_at_eta(
                    plan, subject, eta, solver,
                )?]
            }
            Self::Eta | Self::Joint => {
                let pass = match self {
                    Self::Eta => mantra_engine::conditional_nll_gradient_hessian,
                    _ => mantra_engine::observation_nll_joint_gradient_hessian,
                };
                let (value, gradient, hessian) = pass(plan, subject, eta, solver)?;
                let rows = hessian.into_iter().flatten();
                std::iter::once(value).chain(gradient).chain(rows).collect()
            }
        };
        Ok(numbers.into_iter().map(f64::to_bits).collect())
    }
}

pub struct Outcome {
    pub package: String,
    pub items: usize,
    pub different: usize,
    /// `Err` where the plan has no batched form.
    pub report: Result<OdeBatchReport, String>,
    /// Seconds: the batch the first time (its kernels compiled), again, and the engine's items
    /// on every thread of this machine.
    pub first: f64,
    pub again: f64,
    pub engine: f64,
}

fn latent(plan: &ExecutableModelPlan, item: usize) -> Vec<f64> {
    (0..plan.eta_ids.len())
        .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
        .collect()
}

/// Every package under `examples/models` whose subjects' observations are scored by a
/// single-level solve: `draws` latent vectors of at most `subjects` subjects. `each` is told of a
/// package when it ends.
pub fn outcomes(
    backend: Arc<dyn OdeBatchBackend>,
    method: GenericOdeSolverMethod,
    pass: Pass,
    subjects: usize,
    draws: usize,
    mut each: impl FnMut(&Outcome),
) -> Vec<Outcome> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let mut directories: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("events.json").is_file())
        .collect();
    directories.sort();
    let solver = GenericOdeSolverPolicy {
        value_only: method,
        second_order: method,
        ..Default::default()
    };
    let mut out = Vec::new();
    for directory in directories {
        let plan = std::fs::read(directory.join("model.json")).ok();
        let Some(plan) = plan
            .and_then(|bytes| load_model_package(&bytes).ok())
            .and_then(|loaded| loaded.package.compile().ok())
            .filter(|plan| plan.ode_tape_leaf_ids().is_some())
        else {
            continue;
        };
        let events = std::fs::read(directory.join("events.json")).unwrap();
        let events = mantra_data::load_event_document(&events).unwrap().document;
        let events = mantra_data::compile_event_document(&events).unwrap();
        let plan =
            mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations)
                .unwrap();
        let population: Vec<_> = events
            .subjects
            .iter()
            .take(subjects)
            .map(|subject| (&plan, subject))
            .collect();
        let items: Vec<usize> = (0..population.len() * draws)
            .map(|item| item / draws)
            .collect();
        let work = |item: usize| {
            let subject = population[items[item]].1;
            pass.run(&plan, subject, &latent(&plan, item), solver)
                .map_err(|error| error.to_string())
        };
        let report = OdeBatch::of_order(backend.clone(), &plan, &solver, pass.order(&plan))
            .map_err(|error| error.to_string());
        let mut outcome = Outcome {
            package: directory.file_name().unwrap().to_string_lossy().into(),
            items: items.len(),
            different: 0,
            report: Err(String::new()),
            first: 0.0,
            again: 0.0,
            engine: 0.0,
        };
        outcome.report = report.map(|batch| {
            let timed = |run: &mut dyn FnMut()| {
                let start = Instant::now();
                run();
                start.elapsed().as_secs_f64()
            };
            let mut expected = Vec::new();
            let indices: Vec<usize> = (0..items.len()).collect();
            outcome.engine =
                timed(&mut || expected = mantra_exec::map(Axis::Point, &indices, |&at| work(at)));
            let mut run = || {
                let mut last = OdeBatchReport::default();
                let seconds = timed(&mut || {
                    let (found, report) = batch.evaluate(&population, &items, work);
                    let differ = indices.iter().filter(|&&at| found[at] != expected[at]);
                    outcome.different += differ.count();
                    last = report;
                });
                (seconds, last)
            };
            let first = run().0;
            let (again, report) = run();
            (outcome.first, outcome.again) = (first, again);
            report
        });
        each(&outcome);
        out.push(outcome);
    }
    out
}
